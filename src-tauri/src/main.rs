#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[cfg(all(not(debug_assertions), not(feature = "custom-protocol")))]
compile_error!("Release 构建必须开启 custom-protocol 特性，确保前端资源离线内嵌而非连接 devUrl。");

mod backend;
mod env_bootstrap;
mod i18n;
mod win_job;

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use tauri::menu::{MenuBuilder, MenuItemBuilder};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{Emitter, Manager, State};

use backend::{BackendConfig, BackendManager};
use env_bootstrap::{ensure_python_env, ensure_webview2, resolve_app_root};
use i18n::{detect_lang, strings};
use win_job::{show_message_box, MutexGuardHandle};

#[cfg(windows)]
use std::os::windows::process::CommandExt;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

struct AppState {
    backend: BackendManager,
    app_mutex: Mutex<Option<MutexGuardHandle>>,
    launcher_mutex: Mutex<Option<MutexGuardHandle>>,
    allow_exit: AtomicBool,
}

fn show_main_window(app: &tauri::AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.unminimize();
        let _ = win.show();
        let _ = win.set_focus();
    }
}

fn quit_app_completely(app: &tauri::AppHandle) {
    if let Some(st) = app.try_state::<AppState>() {
        st.allow_exit.store(true, Ordering::SeqCst);
        st.backend.stop();
        if let Ok(mut g) = st.app_mutex.lock() {
            if let Some(m) = g.take() {
                m.release_and_close();
            }
        }
        if let Ok(mut g) = st.launcher_mutex.lock() {
            if let Some(m) = g.take() {
                m.release_and_close();
            }
        }
    }
    app.exit(0);
}

#[tauri::command]
fn get_backend_config(state: State<'_, AppState>) -> Result<BackendConfig, String> {
    state.backend.get_config()
}

#[tauri::command]
fn start_window_drag(window: tauri::WebviewWindow) -> Result<(), String> {
    #[cfg(windows)]
    {
        let win = window.clone();
        window
            .run_on_main_thread(move || {
                if let Ok(hwnd) = win.hwnd() {
                    win_job::begin_native_window_drag(hwnd.0 as usize);
                }
            })
            .map_err(|e| format!("触发窗口拖动失败: {e}"))?;
        return Ok(());
    }

    #[cfg(not(windows))]
    {
        window
            .start_dragging()
            .map_err(|e| format!("触发窗口拖动失败: {e}"))
    }
}

#[tauri::command]
fn open_external_url(url: String) -> Result<(), String> {
    let trimmed = url.trim();
    if !(trimmed.starts_with("https://") || trimmed.starts_with("http://")) {
        return Err("仅允许打开 http:// 或 https:// 外部链接".to_string());
    }

    #[cfg(windows)]
    {
        let mut cmd = Command::new("rundll32.exe");
        cmd.args(["url.dll,FileProtocolHandler", trimmed]);
        cmd.creation_flags(CREATE_NO_WINDOW);
        cmd.spawn()
            .map_err(|e| format!("无法拉起系统浏览器打开链接: {e}"))?;
        return Ok(());
    }

    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .arg(trimmed)
            .spawn()
            .map_err(|e| format!("无法打开链接: {e}"))?;
        return Ok(());
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        Command::new("xdg-open")
            .arg(trimmed)
            .spawn()
            .map_err(|e| format!("无法打开链接: {e}"))?;
        return Ok(());
    }
}

#[tauri::command]
fn force_kill_and_restart_backend(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
) -> Result<BackendConfig, String> {
    let cfg = state.backend.force_kill_and_restart()?;
    let _ = app.emit("backend-reconnected", &cfg);
    Ok(cfg)
}

fn validate_update_installer_path(app_root: &std::path::Path, installer_path: &str) -> Result<PathBuf, String> {
    let trimmed = installer_path.trim();
    if trimmed.is_empty() {
        return Err("更新安装包路径不能为空".to_string());
    }
    let inst = PathBuf::from(trimmed);
    if !inst.is_file() {
        return Err(format!("找不到待安装更新包: {}", inst.display()));
    }
    let is_exe = inst
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case("exe"))
        .unwrap_or(false);
    if !is_exe {
        return Err("更新安装包必须为 .exe 可执行文件".to_string());
    }
    let canon_inst = std::fs::canonicalize(&inst)
        .map_err(|e| format!("无法规范化更新安装包路径: {e}"))?;

    let mut allowed_dirs: Vec<PathBuf> = vec![app_root.join(".cache").join("updates")];
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        if !local_app.trim().is_empty() {
            allowed_dirs.push(PathBuf::from(local_app).join("omip").join("cache").join("updates"));
        }
    }
    let in_allowed_dir = allowed_dirs.iter().any(|dir| {
        if let Ok(canon_dir) = std::fs::canonicalize(dir) {
            canon_inst.starts_with(&canon_dir)
        } else {
            false
        }
    });
    if !in_allowed_dir {
        return Err(format!(
            "安全拒绝：更新包必须位于应用更新缓存目录内 ({})",
            canon_inst.display()
        ));
    }
    Ok(canon_inst)
}

#[tauri::command]
fn launch_silent_update(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    installer_path: String,
) -> Result<(), String> {
    let app_root = state.backend.app_root().to_path_buf();
    if app_root.join(".git").exists() {
        return Err("检测到 .git 开发源码目录，禁止运行覆盖安装包，请使用 git pull 更新。".to_string());
    }

    let inst = validate_update_installer_path(&app_root, &installer_path)?;

    // 1. 停止 Python 后端释放显存与 .venv 句柄
    state.backend.stop();

    // 2. 主动释放所有应用并发锁，确保 Inno Setup /VERYSILENT 不命中 AppMutex 报错
    if let Ok(mut g) = state.app_mutex.lock() {
        if let Some(m) = g.take() {
            m.release_and_close();
        }
    }
    if let Ok(mut g) = state.launcher_mutex.lock() {
        if let Some(m) = g.take() {
            m.release_and_close();
        }
    }

    // 3. 拉起轻量隐藏跳板：等待当前 omip.exe PID 完全退出（最多 8 秒）后再执行全程无界面静默覆盖安装
    let my_pid = std::process::id();
    let inst_escaped = inst.to_string_lossy().replace('\'', "''");
    let root_escaped = app_root.to_string_lossy().replace('\'', "''");
    let ui_str = strings(detect_lang(Some(&app_root)));
    let upd_title_esc = ui_str.update_fail_title.replace('\'', "''");
    let upd_prefix_esc = ui_str.update_fail_prefix.replace('\'', "''");
    let upd_log_hint_esc = ui_str.update_fail_log_hint.replace('\'', "''");

    let ps_script = format!(
        "$logDir = Join-Path $env:LOCALAPPDATA 'omip\\logs'; \
        New-Item -ItemType Directory -Force -Path $logDir | Out-Null; \
        $logFile = Join-Path $logDir 'updater_trampoline.log'; \
        try {{ \
            $p = {my_pid}; $deadline = (Get-Date).AddSeconds(8); \
            while ((Get-Date) -lt $deadline) {{ if (-not (Get-Process -Id $p -ErrorAction SilentlyContinue)) {{ break }}; Start-Sleep -Milliseconds 150 }}; \
            Start-Sleep -Milliseconds 300; \
            $root = '{root_escaped}'; \
            \"[$(Get-Date -Format o)] Launching silent updater for $root\" | Out-File -FilePath $logFile -Append -Encoding utf8; \
            $proc = Start-Process -FilePath '{inst_escaped}' -ArgumentList @('/VERYSILENT', '/CLOSEAPPLICATIONS', '/SUPPRESSMSGBOXES', '/NORESTART', ('/DIR=\"' + $root + '\"'), '/UPDATE=1') -PassThru -Wait; \
            \"[$(Get-Date -Format o)] Updater exited with code $($proc.ExitCode)\" | Out-File -FilePath $logFile -Append -Encoding utf8; \
            if ($proc.ExitCode -ne 0) {{ throw \"Installer exit code: $($proc.ExitCode)\" }} \
        }} catch {{ \
            $msg = $_.Exception.Message; \
            \"[$(Get-Date -Format o)] ERROR: $msg\" | Out-File -FilePath $logFile -Append -Encoding utf8; \
            Add-Type -AssemblyName PresentationFramework -ErrorAction SilentlyContinue; \
            [System.Windows.MessageBox]::Show(('{upd_prefix_esc}' + $msg + \"`n\" + '{upd_log_hint_esc}' + $logFile), '{upd_title_esc}', 'OK', 'Error') | Out-Null \
        }}"
    );

    let mut cmd = Command::new("powershell.exe");
    cmd.args([
        "-NoLogo",
        "-ExecutionPolicy",
        "Bypass",
        "-WindowStyle",
        "Hidden",
        "-Command",
        &ps_script,
    ]);
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    cmd.spawn()
        .map_err(|e| format!("拉起更新跳板进程失败: {e}"))?;

    state.allow_exit.store(true, Ordering::SeqCst);
    app.exit(0);
    Ok(())
}

fn main() {
    let sys_strings = strings(detect_lang(None));

    // 继承三把原版锁：启动器锁 + 应用运行互斥量
    let (launcher_guard, _) = match MutexGuardHandle::acquire("Global\\MIDI AI Studio Launcher Lock") {
        Ok(res) => res,
        Err(e) => {
            show_message_box(sys_strings.startup_failed_title, &e, true);
            std::process::exit(1);
        }
    };

    let (app_guard, already_running) =
        match MutexGuardHandle::acquire("Global\\MIDI_AI_Studio_App_Running") {
            Ok(res) => res,
            Err(e) => {
                show_message_box(sys_strings.startup_failed_title, &e, true);
                std::process::exit(1);
            }
        };

    if already_running {
        show_message_box(
            sys_strings.already_running_title,
            sys_strings.already_running_body,
            false,
        );
        std::process::exit(0);
    }

    let app_root = match resolve_app_root() {
        Ok(r) => r,
        Err(e) => {
            show_message_box(sys_strings.startup_failed_title, &e, true);
            std::process::exit(1);
        }
    };

    let ui_strings = strings(detect_lang(Some(&app_root)));

    if let Err(e) = ensure_webview2(&app_root) {
        eprintln!("WebView2 check failed: {e}");
        std::process::exit(1);
    }

    let python_exe = match ensure_python_env(&app_root) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("Python environment check failed: {e}");
            std::process::exit(1);
        }
    };

    let backend = BackendManager::new(app_root, python_exe);
    if let Err(e) = backend.start() {
        show_message_box(ui_strings.backend_failed_title, &e, true);
        std::process::exit(1);
    }

    let state = AppState {
        backend,
        app_mutex: Mutex::new(Some(app_guard)),
        launcher_mutex: Mutex::new(Some(launcher_guard)),
        allow_exit: AtomicBool::new(false),
    };

    let tray_show_label = ui_strings.tray_show;
    let tray_quit_label = ui_strings.tray_quit;
    let tray_tooltip_label = ui_strings.tray_tooltip;

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(state)
        .setup(move |app| {
            let show_item = MenuItemBuilder::with_id("show", tray_show_label).build(app)?;
            let quit_item = MenuItemBuilder::with_id("quit", tray_quit_label).build(app)?;
            let menu = MenuBuilder::new(app).items(&[&show_item, &quit_item]).build()?;

            let mut tray_builder = TrayIconBuilder::with_id("omip-tray")
                .menu(&menu)
                .show_menu_on_left_click(false)
                .tooltip(tray_tooltip_label);
            if let Some(icon) = app.default_window_icon().cloned() {
                tray_builder = tray_builder.icon(icon);
            }
            tray_builder
                .on_menu_event(|app, event| match event.id().as_ref() {
                    "show" => show_main_window(app),
                    "quit" => quit_app_completely(app),
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| match event {
                    TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    }
                    | TrayIconEvent::DoubleClick {
                        button: MouseButton::Left,
                        ..
                    } => {
                        show_main_window(tray.app_handle());
                    }
                    _ => {}
                })
                .build(app)?;
            Ok(())
        })
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                let allow = window
                    .app_handle()
                    .try_state::<AppState>()
                    .map(|st| st.allow_exit.load(Ordering::SeqCst))
                    .unwrap_or(false);
                if !allow {
                    api.prevent_close();
                    let _ = window.hide();
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            get_backend_config,
            start_window_drag,
            open_external_url,
            force_kill_and_restart_backend,
            launch_silent_update
        ])
        .build(tauri::generate_context!())
        .expect("构建 Tauri 应用上下文失败");

    app.run(|app_handle, event| {
        if let tauri::RunEvent::Exit = event {
            if let Some(st) = app_handle.try_state::<AppState>() {
                st.backend.stop();
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::validate_update_installer_path;

    #[test]
    fn update_installer_guard_blocks_outside_or_non_exe() {
        let base = std::env::temp_dir().join(format!("omip_upd_guard_{}", std::process::id()));
        let updates_dir = base.join(".cache").join("updates");
        let _ = std::fs::create_dir_all(&updates_dir);

        let valid_exe = updates_dir.join("omip_Setup.exe");
        let _ = std::fs::write(&valid_exe, b"MZtest");
        assert!(validate_update_installer_path(&base, &valid_exe.to_string_lossy()).is_ok());

        let bad_ext = updates_dir.join("omip_Setup.bat");
        let _ = std::fs::write(&bad_ext, b"@echo hi");
        assert!(validate_update_installer_path(&base, &bad_ext.to_string_lossy()).is_err());

        let outside_exe = base.join("evil.exe");
        let _ = std::fs::write(&outside_exe, b"MZevil");
        assert!(validate_update_installer_path(&base, &outside_exe.to_string_lossy()).is_err());

        let _ = std::fs::remove_dir_all(&base);
    }
}
