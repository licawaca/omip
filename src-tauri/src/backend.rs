use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::Serialize;
use uuid::Uuid;

use crate::win_job::JobHandle;

#[cfg(windows)]
use std::os::windows::process::CommandExt;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, Serialize)]
pub struct BackendConfig {
    pub port: u16,
    pub token: String,
}

struct BackendInstance {
    port: u16,
    token: String,
    child: Child,
    job: JobHandle,
}

pub struct BackendManager {
    app_root: PathBuf,
    python_exe: PathBuf,
    inner: Arc<Mutex<Option<BackendInstance>>>,
}

impl BackendManager {
    pub fn new(app_root: PathBuf, python_exe: PathBuf) -> Self {
        Self {
            app_root,
            python_exe,
            inner: Arc::new(Mutex::new(None)),
        }
    }

    pub fn app_root(&self) -> &Path {
        &self.app_root
    }

    pub fn start(&self) -> Result<BackendConfig, String> {
        let mut guard = self.inner.lock().map_err(|e| e.to_string())?;
        if let Some(inst) = guard.as_ref() {
            return Ok(BackendConfig {
                port: inst.port,
                token: inst.token.clone(),
            });
        }
        let inst = spawn_backend_process(&self.app_root, &self.python_exe)?;
        let cfg = BackendConfig {
            port: inst.port,
            token: inst.token.clone(),
        };
        *guard = Some(inst);
        Ok(cfg)
    }

    pub fn get_config(&self) -> Result<BackendConfig, String> {
        {
            let guard = self.inner.lock().map_err(|e| e.to_string())?;
            if let Some(inst) = guard.as_ref() {
                return Ok(BackendConfig {
                    port: inst.port,
                    token: inst.token.clone(),
                });
            }
        }
        self.start()
    }

    pub fn stop(&self) {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if let Some(mut inst) = guard.take() {
            inst.job.terminate();
            let _ = inst.child.kill();
            let _ = inst.child.wait();
        }
    }

    pub fn force_kill_and_restart(&self) -> Result<BackendConfig, String> {
        self.stop();
        // 留出极短窗口确保 OS 完成进程句柄与显存上下文释放
        std::thread::sleep(Duration::from_millis(250));
        self.start()
    }
}

impl Drop for BackendManager {
    fn drop(&mut self) {
        self.stop();
    }
}

fn spawn_backend_process(app_root: &Path, python_exe: &Path) -> Result<BackendInstance, String> {
    let token = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
    let job = JobHandle::new_kill_on_close()?;

    let mut cmd = Command::new(python_exe);
    cmd.args([
        "-m",
        "midi_ai.server",
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--token",
        &token,
    ])
    .current_dir(app_root)
    .env("PYTHONUNBUFFERED", "1")
    .env("PYTHONUTF8", "1")
    .env("PYTHONIOENCODING", "utf-8:replace")
    .env("OMIP_ROOT", app_root)
    .env("PYTHONPATH", app_root.join("src"))
    .stdout(Stdio::piped())
    .stderr(Stdio::null());

    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("启动 Python AI 后端失败: {e}"))?;

    if let Err(err) = job.assign_pid(child.id()) {
        let _ = child.kill();
        let _ = child.wait();
        return Err(err);
    }

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "无法捕获 Python 后端 stdout".to_string())?;

    let (tx, rx) = std::sync::mpsc::channel::<Result<u16, String>>();
    std::thread::spawn(move || {
        let reader = BufReader::new(stdout);
        drain_stdout_for_ready(reader, |port| {
            let _ = tx.send(Ok(port));
        }, || {
            let _ = tx.send(Err("Python 后端在就绪前意外退出".to_string()));
        });
    });

    let deadline = Instant::now() + Duration::from_secs(30);
    let port = loop {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            job.terminate();
            let _ = child.kill();
            let _ = child.wait();
            return Err("等待 Python AI 后端启动超时 (30s)".to_string());
        }
        match rx.recv_timeout(rem.min(Duration::from_millis(300))) {
            Ok(Ok(p)) => break p,
            Ok(Err(e)) => {
                job.terminate();
                let _ = child.kill();
                let _ = child.wait();
                return Err(e);
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if let Ok(Some(status)) = child.try_wait() {
                    job.terminate();
                    return Err(format!("Python AI 后端启动退出 ({status})"));
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                job.terminate();
                let _ = child.kill();
                let _ = child.wait();
                return Err("Python 后端输出管道异常断开".to_string());
            }
        }
    };

    Ok(BackendInstance {
        port,
        token,
        child,
        job,
    })
}

fn parse_ready_port(line: &str) -> Option<u16> {
    let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
    let json_part = trimmed.strip_prefix("OMIP_SERVER_READY ")?;
    let val = serde_json::from_str::<serde_json::Value>(json_part).ok()?;
    let port = val.get("port")?.as_u64()?;
    u16::try_from(port).ok()
}

/// 持续按原始字节读取后端 stdout 并排空至 EOF，绝不因非 UTF-8 字节提前关闭管道。
fn drain_stdout_for_ready<R: BufRead, FReady, FExit>(
    mut reader: R,
    mut on_ready: FReady,
    mut on_exit_before_ready: FExit,
) -> usize
where
    FReady: FnMut(u16),
    FExit: FnMut(),
{
    let mut buf = Vec::with_capacity(256);
    let mut sent = false;
    let mut lines_drained = 0usize;
    loop {
        buf.clear();
        match reader.read_until(b'\n', &mut buf) {
            Ok(0) => break,
            Ok(_) => {
                lines_drained += 1;
                if !sent {
                    let line = String::from_utf8_lossy(&buf);
                    if let Some(port) = parse_ready_port(&line) {
                        on_ready(port);
                        sent = true;
                    }
                }
            }
            Err(_) => break,
        }
    }
    if !sent {
        on_exit_before_ready();
    }
    lines_drained
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn drain_stdout_tolerates_non_utf8_and_drains_until_eof() {
        let mut payload = Vec::new();
        // 模拟 Windows 中文环境下偶发的非 UTF-8（如 GBK）输出行
        payload.extend_from_slice(b"\xd6\xd0\xce\xc4 GBK log line\r\n");
        payload.extend_from_slice(b"OMIP_SERVER_READY {\"port\":18123}\r\n");
        payload.extend_from_slice(b"\xd6\xd0\xce\xc4 trailing log line\r\n");

        let mut ready_port = None;
        let mut exited_early = false;
        let count = drain_stdout_for_ready(
            Cursor::new(payload),
            |p| ready_port = Some(p),
            || exited_early = true,
        );

        assert_eq!(ready_port, Some(18123));
        assert!(!exited_early);
        assert_eq!(count, 3);
    }
}
