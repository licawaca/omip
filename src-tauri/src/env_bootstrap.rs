use std::path::{Path, PathBuf};
use std::process::Command;

use crate::i18n::{detect_lang, strings};
use crate::win_job::{check_webview2_installed, is_setup_locked, show_message_box};

#[cfg(windows)]
use std::os::windows::process::CommandExt;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// 定位应用根目录：安装态为 omip.exe 同级目录，开发态向上查找同时包含 src/midi_ai 与 bootstrap/check_env.py 的目录
pub fn resolve_app_root() -> Result<PathBuf, String> {
    let exe = std::env::current_exe().map_err(|e| format!("无法获取当前可执行文件路径: {e}"))?;
    let mut cur = exe
        .parent()
        .ok_or_else(|| "无法获取可执行文件所在目录".to_string())?
        .to_path_buf();

    for _ in 0..6 {
        if cur.join("src").join("midi_ai").is_dir() && cur.join("bootstrap").join("check_env.py").is_file()
        {
            return Ok(cur);
        }
        match cur.parent() {
            Some(p) => cur = p.to_path_buf(),
            None => break,
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        let mut c = cwd;
        for _ in 0..4 {
            if c.join("src").join("midi_ai").is_dir() && c.join("bootstrap").join("check_env.py").is_file()
            {
                return Ok(c);
            }
            match c.parent() {
                Some(p) => c = p.to_path_buf(),
                None => break,
            }
        }
    }

    Err("未找到 omip 核心源码与环境脚本目录 (src/midi_ai)".to_string())
}

/// Win10 / LTSC 未装 WebView2 Runtime 时尝试本地安装或弹窗指引
pub fn ensure_webview2(app_root: &Path) -> Result<(), String> {
    if check_webview2_installed() {
        return Ok(());
    }

    let local_setup = app_root.join("bootstrap").join("MicrosoftEdgeWebview2Setup.exe");
    if local_setup.is_file() {
        match Command::new(&local_setup).args(["/silent", "/install"]).status() {
            Ok(status) if status.success() && check_webview2_installed() => return Ok(()),
            Ok(_) => {}
            Err(e) => {
                let s = strings(detect_lang(Some(app_root)));
                let msg = format!("{}: {e}", s.webview2_install_fail_prefix);
                show_message_box(s.webview2_install_fail_title, &msg, true);
                return Err(msg);
            }
        }
    }

    let s = strings(detect_lang(Some(app_root)));
    show_message_box(
        s.webview2_missing_title,
        s.webview2_missing_body,
        true,
    );
    Err(s.webview2_missing_title.to_string())
}

/// 检查 .venv 与全部必需 Python 依赖；缺失或增量更新未完成时自动调用 setup.ps1 -IncrementalUpdate
pub fn ensure_python_env(app_root: &Path) -> Result<PathBuf, String> {
    let lang = detect_lang(Some(app_root));
    let s = strings(lang);
    if is_setup_locked(app_root) {
        show_message_box(
            s.setup_locked_title,
            s.setup_locked_body,
            false,
        );
        return Err(s.setup_locked_title.to_string());
    }

    let py = app_root.join(".venv").join("Scripts").join("python.exe");
    let check_script = app_root.join("bootstrap").join("check_env.py");
    let setup_ps1 = app_root.join("bootstrap").join("setup.ps1");

    let env_ok = if py.is_file() && check_script.is_file() {
        let mut cmd = Command::new(&py);
        cmd.arg(&check_script).arg("--quiet").current_dir(app_root);
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);
        cmd.status().map(|s| s.success()).unwrap_or(false)
    } else {
        false
    };

    if env_ok {
        return Ok(py);
    }

    if !setup_ps1.is_file() {
        let msg = format!("{}: {}", s.env_missing_prefix, setup_ps1.display());
        show_message_box(s.env_missing_title, &msg, true);
        return Err(msg);
    }

    // 缺失环境或增量更新待补包时拉起 setup.ps1（允许显示进度窗口便于用户观察进度与诊断）
    let mut cmd = Command::new("powershell.exe");
    cmd.args([
        "-NoLogo",
        "-ExecutionPolicy",
        "Bypass",
        "-NoProfile",
        "-File",
    ])
    .arg(&setup_ps1)
    .arg("-IncrementalUpdate")
    .arg("-Lang")
    .arg(lang.code())
    .arg("-InstallOnly")
    .current_dir(app_root);

    let status = match cmd.status() {
        Ok(st) => st,
        Err(e) => {
            let msg = format!("{}: {e}", s.env_repair_fail_prefix);
            show_message_box(s.env_repair_fail_title, &msg, true);
            return Err(msg);
        }
    };

    if !status.success() {
        show_message_box(
            s.env_init_incomplete_title,
            s.env_init_incomplete_body,
            true,
        );
        return Err("setup.ps1 failed".to_string());
    }

    if !py.is_file() {
        let msg = s.env_init_abnormal_body.to_string();
        show_message_box(s.env_init_abnormal_title, &msg, true);
        return Err(msg);
    }

    Ok(py)
}
