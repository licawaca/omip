use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lang {
    ZhCn,
    ZhTw,
    En,
    Ja,
    Ru,
}

impl Lang {
    pub fn code(self) -> &'static str {
        match self {
            Lang::ZhCn => "zh-CN",
            Lang::ZhTw => "zh-TW",
            Lang::En => "en",
            Lang::Ja => "ja",
            Lang::Ru => "ru",
        }
    }
}

pub struct Strings {
    pub tray_show: &'static str,
    pub tray_quit: &'static str,
    pub tray_tooltip: &'static str,
    pub startup_failed_title: &'static str,
    pub already_running_title: &'static str,
    pub already_running_body: &'static str,
    pub backend_failed_title: &'static str,
    pub webview2_install_fail_title: &'static str,
    pub webview2_install_fail_prefix: &'static str,
    pub webview2_missing_title: &'static str,
    pub webview2_missing_body: &'static str,
    pub setup_locked_title: &'static str,
    pub setup_locked_body: &'static str,
    pub env_missing_title: &'static str,
    pub env_missing_prefix: &'static str,
    pub env_repair_fail_title: &'static str,
    pub env_repair_fail_prefix: &'static str,
    pub env_init_incomplete_title: &'static str,
    pub env_init_incomplete_body: &'static str,
    pub env_init_abnormal_title: &'static str,
    pub env_init_abnormal_body: &'static str,
    pub update_fail_title: &'static str,
    pub update_fail_prefix: &'static str,
    pub update_fail_log_hint: &'static str,
}

const ZH_CN: Strings = Strings {
    tray_show: "显示主窗口",
    tray_quit: "退出 omip",
    tray_tooltip: "omip — AI 音频转 MIDI 工作台（后台运行中）",
    startup_failed_title: "omip 启动失败",
    already_running_title: "omip 已在运行",
    already_running_body: "omip 已在后台运行中，请点击任务栏右下角系统托盘图标恢复主窗口（如需彻底关闭请右键托盘图标选择「退出 omip」）。",
    backend_failed_title: "Python AI 后端启动失败",
    webview2_install_fail_title: "WebView2 安装失败",
    webview2_install_fail_prefix: "启动内置 WebView2 安装器失败",
    webview2_missing_title: "缺少 WebView2 运行时",
    webview2_missing_body: "未检测到 Microsoft Edge WebView2 Runtime（Win10 老版本需补装）。\n\n请先安装 WebView2 Evergreen Bootstrapper 后重新启动 omip。",
    setup_locked_title: "环境安装正在进行中",
    setup_locked_body: "检测到安装/修复脚本正在运行中，请等待环境部署窗口完成后再启动 omip。",
    env_missing_title: "omip 环境缺失",
    env_missing_prefix: "Python 环境不完整且未找到安装脚本",
    env_repair_fail_title: "omip 环境修复失败",
    env_repair_fail_prefix: "启动环境修复脚本失败",
    env_init_incomplete_title: "omip 环境初始化未完成",
    env_init_incomplete_body: "Python 运行环境部署未完成，请检查网络或显卡驱动状态后重试。",
    env_init_abnormal_title: "omip 环境初始化异常",
    env_init_abnormal_body: "setup.ps1 已退出，但仍未生成 .venv\\Scripts\\python.exe",
    update_fail_title: "omip 更新失败",
    update_fail_prefix: "自动静默更新失败：",
    update_fail_log_hint: "详情已记录至 ",
};

const ZH_TW: Strings = Strings {
    tray_show: "顯示主視窗",
    tray_quit: "結束 omip",
    tray_tooltip: "omip — AI 音訊轉 MIDI 工作台（背景執行中）",
    startup_failed_title: "omip 啟動失敗",
    already_running_title: "omip 已在執行中",
    already_running_body: "omip 已在背景執行，請點擊系統匣圖示恢復主視窗（若需完全關閉，請右鍵系統匣圖示選擇「結束 omip」）。",
    backend_failed_title: "Python AI 後端啟動失敗",
    webview2_install_fail_title: "WebView2 安裝失敗",
    webview2_install_fail_prefix: "啟動內建 WebView2 安裝程式失敗",
    webview2_missing_title: "缺少 WebView2 執行階段",
    webview2_missing_body: "未偵測到 Microsoft Edge WebView2 Runtime（Windows 10 舊版本需補裝）。\n\n請先安裝 WebView2 Evergreen Bootstrapper 後再重新啟動 omip。",
    setup_locked_title: "環境安裝進行中",
    setup_locked_body: "偵測到環境安裝或修復程序仍在執行，請等待完成後再啟動 omip。",
    env_missing_title: "omip 環境缺失",
    env_missing_prefix: "Python 環境不完整且找不到安裝指令碼",
    env_repair_fail_title: "omip 環境修復失敗",
    env_repair_fail_prefix: "啟動環境修復指令碼失敗",
    env_init_incomplete_title: "omip 環境初始化未完成",
    env_init_incomplete_body: "Python 執行環境部署尚未完成，請檢查網路或顯示卡驅動程式後重試。",
    env_init_abnormal_title: "omip 環境初始化異常",
    env_init_abnormal_body: "setup.ps1 已結束，但仍未產生 .venv\\Scripts\\python.exe",
    update_fail_title: "omip 更新失敗",
    update_fail_prefix: "自動靜默更新失敗：",
    update_fail_log_hint: "詳細資訊已記錄至 ",
};

const EN: Strings = Strings {
    tray_show: "Show Window",
    tray_quit: "Quit omip",
    tray_tooltip: "omip — AI Audio-to-MIDI Studio (Running in background)",
    startup_failed_title: "omip Startup Failed",
    already_running_title: "omip Is Already Running",
    already_running_body: "omip is running in the background. Click the system tray icon to restore the window (right-click and choose \"Quit omip\" to exit completely).",
    backend_failed_title: "Python AI Backend Failed to Start",
    webview2_install_fail_title: "WebView2 Installation Failed",
    webview2_install_fail_prefix: "Failed to launch built-in WebView2 installer",
    webview2_missing_title: "WebView2 Runtime Missing",
    webview2_missing_body: "Microsoft Edge WebView2 Runtime was not detected (required on older Windows 10 builds).\n\nPlease install WebView2 Evergreen Bootstrapper and relaunch omip.",
    setup_locked_title: "Environment Setup In Progress",
    setup_locked_body: "A setup or repair script is already running. Please wait for the deployment window to finish before launching omip.",
    env_missing_title: "omip Environment Missing",
    env_missing_prefix: "Python environment is incomplete and setup script was not found",
    env_repair_fail_title: "omip Environment Repair Failed",
    env_repair_fail_prefix: "Failed to launch environment repair script",
    env_init_incomplete_title: "omip Environment Incomplete",
    env_init_incomplete_body: "Python environment setup did not complete. Please check your network or GPU driver and try again.",
    env_init_abnormal_title: "omip Environment Error",
    env_init_abnormal_body: "setup.ps1 exited, but .venv\\Scripts\\python.exe was still not created.",
    update_fail_title: "omip Update Failed",
    update_fail_prefix: "Silent update failed: ",
    update_fail_log_hint: "Details saved to ",
};

const JA: Strings = Strings {
    tray_show: "メインウィンドウを表示",
    tray_quit: "omip を終了",
    tray_tooltip: "omip — AI 音声・MIDI 採譜スタジオ (バックグラウンド実行中)",
    startup_failed_title: "omip の起動に失敗しました",
    already_running_title: "omip は既に実行中です",
    already_running_body: "omip はバックグラウンドで実行中です。タスクトレイのアイコンをクリックして画面を再表示できます（完全終了は右クリックから「omip を終了」を選択してください）。",
    backend_failed_title: "Python AI バックエンド起動失敗",
    webview2_install_fail_title: "WebView2 インストール失敗",
    webview2_install_fail_prefix: "同梱 WebView2 インストーラーの起動に失敗しました",
    webview2_missing_title: "WebView2 ランタイムが不足しています",
    webview2_missing_body: "Microsoft Edge WebView2 Runtime が見つかりません（古い Windows 10 環境では導入が必要です）。\n\nWebView2 Evergreen Bootstrapper をインストールしてから omip を再起動してください。",
    setup_locked_title: "環境セットアップ実行中",
    setup_locked_body: "環境の構築・修復スクリプトが実行中です。完了するまで待ってから omip を起動してください。",
    env_missing_title: "omip 環境が見つかりません",
    env_missing_prefix: "Python 環境が不完全でセットアップ スクリプトも見つかりません",
    env_repair_fail_title: "omip 環境修復失敗",
    env_repair_fail_prefix: "環境修復スクリプトの起動に失敗しました",
    env_init_incomplete_title: "omip 環境初期化未完了",
    env_init_incomplete_body: "Python 実行環境の構築が完了しませんでした。ネットワークまたは GPU ドライバーを確認して再試行してください。",
    env_init_abnormal_title: "omip 環境初期化異常",
    env_init_abnormal_body: "setup.ps1 は終了しましたが .venv\\Scripts\\python.exe が生成されませんでした。",
    update_fail_title: "omip 更新失敗",
    update_fail_prefix: "サイレント更新に失敗しました：",
    update_fail_log_hint: "詳細は次のログを確認してください：",
};

const RU: Strings = Strings {
    tray_show: "Показать окно",
    tray_quit: "Выход из omip",
    tray_tooltip: "omip — AI Аудио-в-MIDI студия (работает в фоне)",
    startup_failed_title: "Ошибка запуска omip",
    already_running_title: "omip уже запущен",
    already_running_body: "omip уже работает в фоновом режиме. Нажмите на значок в системном трее, чтобы открыть окно (или выберите «Выход из omip» в контекстном меню).",
    backend_failed_title: "Не удалось запустить ИИ-сервер Python",
    webview2_install_fail_title: "Ошибка установки WebView2",
    webview2_install_fail_prefix: "Не удалось запустить встроенный установщик WebView2",
    webview2_missing_title: "Отсутствует WebView2 Runtime",
    webview2_missing_body: "Среда Microsoft Edge WebView2 Runtime не найдена (требуется для старых версий Windows 10).\n\nУстановите WebView2 Evergreen Bootstrapper и перезапустите omip.",
    setup_locked_title: "Идёт настройка среды",
    setup_locked_body: "Скрипт установки или восстановления уже запущен. Дождитесь его завершения и повторите запуск omip.",
    env_missing_title: "Среда omip отсутствует",
    env_missing_prefix: "Среда Python неполна, и скрипт настройки не найден",
    env_repair_fail_title: "Ошибка восстановления среды omip",
    env_repair_fail_prefix: "Не удалось запустить скрипт восстановления среды",
    env_init_incomplete_title: "Настройка среды omip не завершена",
    env_init_incomplete_body: "Развёртывание среды Python не завершено. Проверьте подключение к сети или драйвер GPU и повторите попытку.",
    env_init_abnormal_title: "Сбой инициализации среды omip",
    env_init_abnormal_body: "setup.ps1 завершился, но файл .venv\\Scripts\\python.exe так и не был создан.",
    update_fail_title: "Ошибка обновления omip",
    update_fail_prefix: "Автоматическое обновление не удалось: ",
    update_fail_log_hint: "Подробности сохранены в ",
};

pub fn strings(lang: Lang) -> &'static Strings {
    match lang {
        Lang::ZhCn => &ZH_CN,
        Lang::ZhTw => &ZH_TW,
        Lang::En => &EN,
        Lang::Ja => &JA,
        Lang::Ru => &RU,
    }
}

pub fn parse_lang_tag(raw: &str) -> Option<Lang> {
    let norm = raw.trim().to_ascii_lowercase().replace('_', "-");
    if norm.is_empty() {
        return None;
    }
    if norm == "zh-tw" || norm == "zh-hk" || norm == "zh-mo" || norm.starts_with("zh-hant") {
        return Some(Lang::ZhTw);
    }
    if norm == "zh-cn" || norm == "zh-sg" || norm.starts_with("zh-hans") || norm == "zh" {
        return Some(Lang::ZhCn);
    }
    if norm == "ja" || norm.starts_with("ja-") {
        return Some(Lang::Ja);
    }
    if norm == "ru" || norm.starts_with("ru-") {
        return Some(Lang::Ru);
    }
    if norm == "en" || norm.starts_with("en-") {
        return Some(Lang::En);
    }
    None
}

pub fn lang_from_lcid(lcid: u16) -> Lang {
    match lcid {
        0x0404 | 0x0C04 | 0x1404 | 0x7C04 => Lang::ZhTw,
        _ => match lcid & 0x03FF {
            0x0004 => Lang::ZhCn,
            0x0011 => Lang::Ja,
            0x0019 => Lang::Ru,
            _ => Lang::En,
        },
    }
}

#[cfg(windows)]
fn system_ui_lcid() -> u16 {
    extern "system" {
        fn GetUserDefaultUILanguage() -> u16;
    }
    unsafe { GetUserDefaultUILanguage() }
}

#[cfg(not(windows))]
fn system_ui_lcid() -> u16 {
    0x0409
}

pub fn read_settings_lang(app_root: &Path) -> Option<Lang> {
    let candidates = [
        app_root.join(".user_data").join("settings.json"),
        app_root.join("settings.json"),
    ];
    for p in candidates {
        if let Ok(content) = std::fs::read_to_string(p) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&content) {
                if let Some(raw) = val.get("language").and_then(|v| v.as_str()) {
                    if let Some(lang) = parse_lang_tag(raw) {
                        return Some(lang);
                    }
                }
            }
        }
    }
    None
}

pub fn detect_lang(app_root: Option<&Path>) -> Lang {
    if let Some(root) = app_root {
        if let Some(lang) = read_settings_lang(root) {
            return lang;
        }
    }
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        if !local_app.trim().is_empty() {
            let fallback_root = Path::new(&local_app).join("omip");
            if let Some(lang) = read_settings_lang(&fallback_root) {
                return lang;
            }
        }
    }
    lang_from_lcid(system_ui_lcid())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lcid_mapping_5_languages() {
        assert_eq!(lang_from_lcid(0x0804), Lang::ZhCn);
        assert_eq!(lang_from_lcid(0x0404), Lang::ZhTw);
        assert_eq!(lang_from_lcid(0x0C04), Lang::ZhTw);
        assert_eq!(lang_from_lcid(0x0411), Lang::Ja);
        assert_eq!(lang_from_lcid(0x0419), Lang::Ru);
        assert_eq!(lang_from_lcid(0x0409), Lang::En);
        assert_eq!(lang_from_lcid(0x040C), Lang::En);
    }

    #[test]
    fn test_parse_lang_tag_and_settings_read() {
        assert_eq!(parse_lang_tag("zh-CN"), Some(Lang::ZhCn));
        assert_eq!(parse_lang_tag("zh-TW"), Some(Lang::ZhTw));
        assert_eq!(parse_lang_tag("en"), Some(Lang::En));
        assert_eq!(parse_lang_tag("ja"), Some(Lang::Ja));
        assert_eq!(parse_lang_tag("ru"), Some(Lang::Ru));
        assert_eq!(parse_lang_tag("xx-invalid"), None);

        let dir = std::env::temp_dir().join(format!("omip_i18n_test_{}", std::process::id()));
        let ud = dir.join(".user_data");
        let _ = std::fs::create_dir_all(&ud);
        let _ = std::fs::write(ud.join("settings.json"), r#"{"language": "ja"}"#);
        assert_eq!(read_settings_lang(&dir), Some(Lang::Ja));
        assert_eq!(detect_lang(Some(&dir)), Lang::Ja);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
