; =============================================================================
; omip 标准 Windows 图形向导安装包（Inno Setup 6 · 5 语言合一）
;
; 用法（推荐经构建脚本调用）：
;   pwsh -File build\build_installer.ps1
;
; 手动编译：
;   ISCC.exe build\installer.iss
;
; 注意：本文件含多语言字面量，必须以 UTF-8 with BOM 保存后编译；
;       build_installer.ps1 会在调用 ISCC 前自动补齐 BOM。
; =============================================================================

#define MyAppName "omip"
#define MyAppVersion "1.1.2"
#define MyAppPublisher "omip"
; ISPP 会把单花括号当作常量引用展开，字面花括号必须双写
#define AppGuid "{{8F6C4B2E-1F2A-4C3D-9E8B-7A5D3C2B1A09}}"
; 暂存目录（相对本脚本所在目录，由 build_installer.ps1 生成）
#define StageDir "_installer_stage"

[Setup]
; 固定 AppId：保证同一版本的卸载/升级能正确关联
AppId={#AppGuid}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL=
DefaultDirName={localappdata}\Programs\omip
UsePreviousAppDir=yes
DefaultGroupName={#MyAppName}
UsePreviousGroup=yes
DirExistsWarning=no
DisableDirPage=no
; 不预置程序组页（开始菜单快捷方式在 [Icons] 中显式声明）
DisableProgramGroupPage=yes
LicenseFile=..\LICENSE
SetupIconFile=..\src\midi_ai\resources\icons\app_icon.ico
UninstallDisplayIcon={app}\omip.exe
OutputDir=..\dist_installer
OutputBaseFilename=omip_Setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
; 仅当前用户安装，无需管理员权限，安装路径可由向导自由修改
PrivilegesRequired=lowest
; 图形安装时按系统 UI 语言预选，同时允许用户切换 5 种向导语言（/SILENT 与 /VERYSILENT 自动跳过）
ShowLanguageDialog=yes
LanguageDetectionMethod=uilanguage
; 单实例互斥量：必须与 Tauri 宿主（src-tauri/src/main.rs）中的 APP_MUTEX_NAME 完全一致。
AppMutex=Global\MIDI_AI_Studio_App_Running
CloseApplications=yes
CloseApplicationsFilter=all
RestartApplications=no

[Languages]
Name: "chinesesimplified"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "chinesetraditional"; MessagesFile: "compiler:Default.isl,languages\ChineseTraditional.isl"
Name: "japanese"; MessagesFile: "compiler:Languages\Japanese.isl"
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[CustomMessages]
; ---------------------------------------------------------------------------
; 简体中文 (zh-CN)
; ---------------------------------------------------------------------------
chinesesimplified.RunSetupEnv=配置运行环境（按所选显卡档位下载并安装依赖）
chinesesimplified.RunUpgradeSync=正在检查并增量同步新增依赖...
chinesesimplified.RunAppNow=立即运行 omip
chinesesimplified.IconLaunchComment=启动 omip
chinesesimplified.IconReconfigure=切换显卡或修复环境
chinesesimplified.IconReconfigureComment=重新选择显卡档位并修复/补装运行环境
chinesesimplified.IconUninstall=卸载 omip
chinesesimplified.IconUninstallComment=卸载 omip
chinesesimplified.OldVersionFallback=旧版本
chinesesimplified.SameVersionPrompt=已检测到本机已安装相同版本 omip %1（位于：%2）。%n%n是否重新安装？%n（重新安装仅覆盖程序文件，不会清除您的用户数据、设置、已下载模型与加速环境）
chinesesimplified.WebView2Prompt=未检测到 Microsoft Edge WebView2 运行时（Win10 老版本需补装后才能显示界面）。%n%n是否仍继续安装？（omip 启动时也将再次尝试引导补装）
chinesesimplified.DetectSameVersionMsg=已检测到同版本 omip %1 位于：%2%n已自动将安装路径修改为该位置（重新安装不会清除用户数据、已下载模型与运行环境）。
chinesesimplified.DetectUpgradeMsg=已检测到 omip %1 位于：%2%n已自动将安装路径修改为该位置（覆盖安装不会清除用户数据、已下载模型与运行环境）。
chinesesimplified.GpuPageTitle=硬件与下载源
chinesesimplified.GpuPageDesc=向导已读取本机显卡与系统版本并自动预选 PyTorch 运行档位，您可以手动调整。
chinesesimplified.GpuInfoDetected=检测到的显示适配器：%1。
chinesesimplified.GpuInfoMissing=未能读取本机显卡信息，已默认推荐纯 CPU 版本，您也可以手动切换。
chinesesimplified.GpuHintCu128=检测到 NVIDIA RTX 50 系列显卡，已预选 cu128（CUDA 12.8）。
chinesesimplified.GpuHintCu124=检测到 NVIDIA GTX 10/16 或 RTX 20~40 系显卡，已预选 cu124（CUDA 12.4）。
chinesesimplified.GpuHintRocm=检测到 Windows 11 + AMD RDNA 3/4 显卡，已预选 ROCm（实验性，失败将自动回退 CPU）。
chinesesimplified.GpuHintRocmWin10=检测到 AMD RDNA 3/4 显卡，但当前为 Windows 10（ROCm 需 Win11），已安全预选纯 CPU。
chinesesimplified.GpuHintXpu=检测到 Intel Arc / Core Ultra 显卡，已预选 Intel XPU（实验性，失败将自动回退 CPU）。
chinesesimplified.GpuHintCpu=未匹配受支持的独显加速档位，已预选纯 CPU 通用模式（安装与运行均稳定可用）。
chinesesimplified.GpuChoiceCaption=PyTorch 运行档位：
chinesesimplified.RadioCu128=CUDA 12.8（NVIDIA RTX 50 系，Blackwell 及更新架构）
chinesesimplified.RadioCu124=CUDA 12.4（NVIDIA GTX 10/16、RTX 20~40 系及 Quadro/TITAN）
chinesesimplified.RadioRocm=AMD ROCm [实验性 Beta]（仅 Win11 + RX 7000/9000 / AI Max）
chinesesimplified.RadioXpu=Intel XPU [实验性 Beta]（Intel Arc 独显 / Core Ultra 核显）
chinesesimplified.RadioCpu=纯 CPU（通用保底，兼容 AMD RX 6000 及更早显卡 / 老集显 / 无独显）
chinesesimplified.MirrorCaption=依赖下载源：
chinesesimplified.RadioMirrorCn=国内加速镜像（推荐中国大陆用户，阿里云/清华 + 南京大学 PyTorch 源）
chinesesimplified.RadioMirrorOfficial=官方源（pypi.org / download.pytorch.org）
chinesesimplified.BottomHint=安装收尾时会弹出可见的控制台窗口，按上方选择下载并配置环境，请勿关闭该窗口。

; ---------------------------------------------------------------------------
; English (en)
; ---------------------------------------------------------------------------
english.RunSetupEnv=Configure runtime environment (download & install dependencies for selected GPU)
english.RunUpgradeSync=Checking and incrementally syncing dependencies...
english.RunAppNow=Launch omip now
english.IconLaunchComment=Launch omip
english.IconReconfigure=Switch GPU or Repair Environment
english.IconReconfigureComment=Re-select GPU profile and repair or reinstall runtime dependencies
english.IconUninstall=Uninstall omip
english.IconUninstallComment=Uninstall omip
english.OldVersionFallback=previous version
english.SameVersionPrompt=omip %1 is already installed at:%n%2%n%nDo you want to reinstall?%n(Reinstalling updates program files only and preserves your user data, settings, downloaded models, and runtime environment.)
english.WebView2Prompt=Microsoft Edge WebView2 Runtime was not detected (older Windows 10 builds require it to display the UI).%n%nContinue installation anyway? (omip will also prompt to install it on launch.)
english.DetectSameVersionMsg=Detected existing omip %1 at: %2%nInstall path has been set to this folder (your user data, models, and runtime environment will be preserved).
english.DetectUpgradeMsg=Detected existing omip %1 at: %2%nInstall path has been set to this folder (upgrading preserves your user data, models, and runtime environment).
english.GpuPageTitle=Hardware & Download Source
english.GpuPageDesc=The wizard detected your GPU and Windows version to pre-select a PyTorch profile. You may adjust it below.
english.GpuInfoDetected=Detected display adapter(s): %1.
english.GpuInfoMissing=Could not read GPU information; defaulted to CPU mode. You may switch manually below.
english.GpuHintCu128=Detected NVIDIA RTX 50 series GPU; pre-selected cu128 (CUDA 12.8).
english.GpuHintCu124=Detected NVIDIA GTX 10/16 or RTX 20–40 GPU; pre-selected cu124 (CUDA 12.4).
english.GpuHintRocm=Detected Windows 11 + AMD RDNA 3/4 GPU; pre-selected ROCm (Beta, falls back to CPU on failure).
english.GpuHintRocmWin10=Detected AMD RDNA 3/4 GPU on Windows 10 (ROCm requires Win11); safely pre-selected CPU mode.
english.GpuHintXpu=Detected Intel Arc / Core Ultra GPU; pre-selected Intel XPU (Beta, falls back to CPU on failure).
english.GpuHintCpu=No supported dedicated GPU profile matched; pre-selected universal CPU mode.
english.GpuChoiceCaption=PyTorch Runtime Profile:
english.RadioCu128=CUDA 12.8 (NVIDIA RTX 50 series, Blackwell and newer)
english.RadioCu124=CUDA 12.4 (NVIDIA GTX 10/16, RTX 20–40 series, Quadro/TITAN)
english.RadioRocm=AMD ROCm [Experimental Beta] (Win11 only + RX 7000/9000 / AI Max)
english.RadioXpu=Intel XPU [Experimental Beta] (Intel Arc discrete / Core Ultra integrated)
english.RadioCpu=CPU Only (Universal fallback for older AMD/Intel GPUs or integrated graphics)
english.MirrorCaption=Dependency Download Source:
english.RadioMirrorCn=China Mirrors (Aliyun/TUNA + NJU PyTorch wheels)
english.RadioMirrorOfficial=Official Upstream (pypi.org / download.pytorch.org)
english.BottomHint=A console window will open at the end of setup to download and configure Python dependencies. Please do not close it.

; ---------------------------------------------------------------------------
; 繁體中文 (zh-TW)
; ---------------------------------------------------------------------------
chinesetraditional.RunSetupEnv=設定執行環境（依所選顯示卡檔位下載並安裝相依套件）
chinesetraditional.RunUpgradeSync=正在檢查並增量同步新增相依套件...
chinesetraditional.RunAppNow=立即執行 omip
chinesetraditional.IconLaunchComment=啟動 omip
chinesetraditional.IconReconfigure=切換顯示卡或修復環境
chinesetraditional.IconReconfigureComment=重新選擇顯示卡檔位並修復或補裝執行環境
chinesetraditional.IconUninstall=解除安裝 omip
chinesetraditional.IconUninstallComment=解除安裝 omip
chinesetraditional.OldVersionFallback=舊版本
chinesetraditional.SameVersionPrompt=已偵測到本機安裝了相同版本 omip %1（位於：%2）。%n%n確定要重新安裝嗎？%n（重新安裝僅覆蓋程式檔案，不會清除您的使用者資料、設定、已下載模型與加速環境）
chinesetraditional.WebView2Prompt=未偵測到 Microsoft Edge WebView2 執行階段（Windows 10 舊版本需補裝後才能顯示介面）。%n%n仍要繼續安裝嗎？（omip 啟動時亦會再次引導補裝）
chinesetraditional.DetectSameVersionMsg=已偵測到同版本 omip %1 位於：%2%n已自動將安裝路徑設為該位置（重新安裝不會清除使用者資料、模型與執行環境）。
chinesetraditional.DetectUpgradeMsg=已偵測到 omip %1 位於：%2%n已自動將安裝路徑設為該位置（覆蓋安裝不會清除使用者資料、模型與執行環境）。
chinesetraditional.GpuPageTitle=硬體與下載來源
chinesetraditional.GpuPageDesc=精靈已讀取本機顯示卡與系統版本並自動預選 PyTorch 執行檔位，您可手動調整。
chinesetraditional.GpuInfoDetected=偵測到的顯示卡：%1。
chinesetraditional.GpuInfoMissing=未能讀取本機顯示卡資訊，已預設純 CPU 模式，您亦可手動切換。
chinesetraditional.GpuHintCu128=偵測到 NVIDIA RTX 50 系列顯示卡，已預選 cu128（CUDA 12.8）。
chinesetraditional.GpuHintCu124=偵測到 NVIDIA GTX 10/16 或 RTX 20~40 系列顯示卡，已預選 cu124（CUDA 12.4）。
chinesetraditional.GpuHintRocm=偵測到 Windows 11 + AMD RDNA 3/4 顯示卡，已預選 ROCm（實驗性 Beta，失敗將自動退回 CPU）。
chinesetraditional.GpuHintRocmWin10=偵測到 AMD RDNA 3/4 顯示卡，但目前為 Windows 10（ROCm 僅支援 Win11），已安全預選純 CPU。
chinesetraditional.GpuHintXpu=偵測到 Intel Arc / Core Ultra 顯示卡，已預選 Intel XPU（實驗性 Beta，失敗將自動退回 CPU）。
chinesetraditional.GpuHintCpu=未符合受支援的獨顯加速檔位，已預選純 CPU 通用模式。
chinesetraditional.GpuChoiceCaption=PyTorch 執行檔位：
chinesetraditional.RadioCu128=CUDA 12.8（NVIDIA RTX 50 系列，Blackwell 及更新架構）
chinesetraditional.RadioCu124=CUDA 12.4（NVIDIA GTX 10/16、RTX 20~40 系列與 Quadro/TITAN）
chinesetraditional.RadioRocm=AMD ROCm [實驗性 Beta]（僅限 Win11 + RX 7000/9000 / AI Max）
chinesetraditional.RadioXpu=Intel XPU [實驗性 Beta]（Intel Arc 獨顯 / Core Ultra 內顯）
chinesetraditional.RadioCpu=純 CPU（通用保底，相容 AMD RX 6000 及更早顯示卡 / 老內顯 / 無獨顯）
chinesetraditional.MirrorCaption=套件下載來源：
chinesetraditional.RadioMirrorCn=中國大陸加速鏡像（阿里雲 / 清華 + 南京大學 PyTorch Wheels）
chinesetraditional.RadioMirrorOfficial=官方來源（pypi.org / download.pytorch.org，海外推薦）
chinesetraditional.BottomHint=安裝最後階段會開啟主控台視窗以下載並設定環境，請勿關閉該視窗。

; ---------------------------------------------------------------------------
; 日本語 (ja)
; ---------------------------------------------------------------------------
japanese.RunSetupEnv=実行環境を構成（選択した GPU プロファイルに合わせて依存関係をインストール）
japanese.RunUpgradeSync=追加の依存関係を確認して同期しています...
japanese.RunAppNow=今すぐ omip を起動
japanese.IconLaunchComment=omip を起動
japanese.IconReconfigure=GPU 切替・環境修復
japanese.IconReconfigureComment=GPU プロファイルを再選択し、Python 実行環境を修復します
japanese.IconUninstall=omip をアンインストール
japanese.IconUninstallComment=omip をアンインストール
japanese.OldVersionFallback=旧バージョン
japanese.SameVersionPrompt=同じバージョンの omip %1 が既に次の場所へインストールされています：%n%2%n%n再インストールしますか？%n（再インストールではプログラム本体のみ上書きされ、ユーザーデータ・設定・ダウンロード済みモデル・実行環境は保持されます）
japanese.WebView2Prompt=Microsoft Edge WebView2 ランタイムが検出されませんでした（古い Windows 10 では UI 表示に必要です）。%n%nこのままインストールを続行しますか？（起動時にも導入案内が表示されます）
japanese.DetectSameVersionMsg=同一バージョンの omip %1 を検出しました：%2%nインストール先を自動で合わせました（データ・モデル・環境は保持されます）。
japanese.DetectUpgradeMsg=既存の omip %1 を検出しました：%2%n上書き更新先として自動設定しました（データ・モデル・環境は保持されます）。
japanese.GpuPageTitle=ハードウェアとダウンロード元
japanese.GpuPageDesc=GPU と Windows バージョンを自動検出し、推奨の PyTorch プロファイルを選択しました。必要に応じて変更できます。
japanese.GpuInfoDetected=検出されたディスプレイ アダプター：%1
japanese.GpuInfoMissing=GPU 情報を取得できなかったため CPU モードを仮選択しました。手動で変更できます。
japanese.GpuHintCu128=NVIDIA RTX 50 シリーズを検出したため cu128（CUDA 12.8）を選択しました。
japanese.GpuHintCu124=NVIDIA GTX 10/16 または RTX 20〜40 シリーズを検出したため cu124（CUDA 12.4）を選択しました。
japanese.GpuHintRocm=Windows 11 + AMD RDNA 3/4 GPU を検出したため ROCm（実験的 Beta・失敗時は CPU へ自動フォールバック）を選択しました。
japanese.GpuHintRocmWin10=AMD RDNA 3/4 GPU を検出しましたが Windows 10 環境のため（ROCm は Win11 必須）、安全のため CPU を選択しました。
japanese.GpuHintXpu=Intel Arc / Core Ultra GPU を検出したため Intel XPU（実験的 Beta・失敗時は CPU へ自動フォールバック）を選択しました。
japanese.GpuHintCpu=対応する GPU アクセラレーションが見つからないため、汎用 CPU モードを選択しました。
japanese.GpuChoiceCaption=PyTorch 実行プロファイル：
japanese.RadioCu128=CUDA 12.8（NVIDIA RTX 50 シリーズ・Blackwell 以降）
japanese.RadioCu124=CUDA 12.4（NVIDIA GTX 10/16・RTX 20〜40 シリーズ・Quadro/TITAN）
japanese.RadioRocm=AMD ROCm [実験的 Beta]（Win11 専用・RX 7000/9000 / AI Max）
japanese.RadioXpu=Intel XPU [実験的 Beta]（Intel Arc / Core Ultra GPU）
japanese.RadioCpu=CPU のみ（汎用モード・旧 AMD/Intel GPU や内蔵 GPU 向け）
japanese.MirrorCaption=ダウンロード ミラー：
japanese.RadioMirrorCn=中国本土ミラー（Aliyun / TUNA + 南京大学 PyTorch Wheels）
japanese.RadioMirrorOfficial=公式ソース（pypi.org / download.pytorch.org・推奨）
japanese.BottomHint=インストールの最後にコンソール ウィンドウが開き、必要なライブラリを自動導入します。閉じずにお待ちください。

; ---------------------------------------------------------------------------
; Русский (ru)
; ---------------------------------------------------------------------------
russian.RunSetupEnv=Настроить среду (скачать и установить зависимости для выбранного GPU)
russian.RunUpgradeSync=Проверка и синхронизация зависимостей...
russian.RunAppNow=Запустить omip сейчас
russian.IconLaunchComment=Запустить omip
russian.IconReconfigure=Сменить GPU или восстановить среду
russian.IconReconfigureComment=Выбрать профиль GPU заново и восстановить зависимости Python
russian.IconUninstall=Удалить omip
russian.IconUninstallComment=Удалить omip
russian.OldVersionFallback=предыдущая версия
russian.SameVersionPrompt=Версия omip %1 уже установлена в:%n%2%n%nПереустановить?%n(Переустановка заменит только файлы программы и сохранит ваши настройки, модели и среду Python.)
russian.WebView2Prompt=Среда Microsoft Edge WebView2 Runtime не найдена (требуется для интерфейса на старых версиях Windows 10).%n%nПродолжить установку? (omip также предложит установить её при запуске.)
russian.DetectSameVersionMsg=Найдена та же версия omip %1 в: %2%nПуть установки выбран автоматически (данные, модели и среда сохраняются).
russian.DetectUpgradeMsg=Найдена версия omip %1 в: %2%nПуть обновления выбран автоматически (данные, модели и среда сохраняются).
russian.GpuPageTitle=Оборудование и источник загрузки
russian.GpuPageDesc=Мастер определил видеокарту и версию Windows и выбрал профиль PyTorch. При необходимости измените выбор.
russian.GpuInfoDetected=Обнаруженные видеоадаптеры: %1.
russian.GpuInfoMissing=Не удалось определить GPU; выбран режим CPU. Вы можете изменить профиль вручную.
russian.GpuHintCu128=Обнаружена NVIDIA RTX 50; выбран профиль cu128 (CUDA 12.8).
russian.GpuHintCu124=Обнаружена NVIDIA GTX 10/16 или RTX 20–40; выбран профиль cu124 (CUDA 12.4).
russian.GpuHintRocm=Обнаружена Windows 11 + AMD RDNA 3/4; выбран ROCm (Beta, при сбое переключится на CPU).
russian.GpuHintRocmWin10=Обнаружена AMD RDNA 3/4 на Windows 10 (ROCm требует Win11); безопасно выбран режим CPU.
russian.GpuHintXpu=Обнаружена Intel Arc / Core Ultra; выбран Intel XPU (Beta, при сбое переключится на CPU).
russian.GpuHintCpu=Подходящий дискретный GPU не найден; выбран универсальный режим CPU.
russian.GpuChoiceCaption=Профиль PyTorch:
russian.RadioCu128=CUDA 12.8 (NVIDIA RTX 50, архитектура Blackwell и новее)
russian.RadioCu124=CUDA 12.4 (NVIDIA GTX 10/16, RTX 20–40, Quadro/TITAN)
russian.RadioRocm=AMD ROCm [Beta] (только Win11 + RX 7000/9000 / AI Max)
russian.RadioXpu=Intel XPU [Beta] (дискретная Intel Arc / встройка Core Ultra)
russian.RadioCpu=Только CPU (универсальный режим для старых AMD/Intel и систем без dGPU)
russian.MirrorCaption=Источник пакетов:
russian.RadioMirrorCn=Зеркала Китая (Aliyun / TUNA + NJU PyTorch)
russian.RadioMirrorOfficial=Официальный источник (pypi.org / download.pytorch.org)
russian.BottomHint=В конце установки откроется окно консоли для настройки среды Python. Не закрывайте его до завершения.

[Files]
; Tauri 2 原生宿主程序（WebView2 + Job Object + 三锁保护）
Source: "{#StageDir}\omip.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\WebView2Loader.dll"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
; 启动脚本与许可合规文件（不附带面向开发者的 README.md）
Source: "{#StageDir}\main.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\THIRD_PARTY_LICENSES.md"; DestDir: "{app}"; Flags: ignoreversion
; 内置独立 uv（用于离线创建 .venv 与增量安装，缺失时由 setup.ps1 回退系统 uv）
Source: "{#StageDir}\bin\uv.exe"; DestDir: "{app}\bin"; Flags: ignoreversion skipifsourcedoesntexist
; 可选 MuScriptor GGUF 原生 Sidecar 与适配桥（存在时随包安装）
Source: "{#StageDir}\bin\omip-muscriptor-gguf.exe"; DestDir: "{app}\bin"; Flags: ignoreversion skipifsourcedoesntexist
Source: "{#StageDir}\native\muscriptor-gguf-sidecar\omip_sidecar_bridge.py"; DestDir: "{app}\native\muscriptor-gguf-sidecar"; Flags: ignoreversion skipifsourcedoesntexist
; 环境自检与安装脚本
Source: "{#StageDir}\bootstrap\*"; DestDir: "{app}\bootstrap"; Flags: recursesubdirs createallsubdirs ignoreversion; Excludes: "*.pyc;*.pyo"
; 程序源码与资源：严格排除旧 PySide6 GUI、__pycache__、模型权重、开发用音色库
Source: "{#StageDir}\src\*"; DestDir: "{app}\src"; Flags: recursesubdirs createallsubdirs ignoreversion; Excludes: "__pycache__;*.pyc;*.pyo;*.pt;*.pth;*.onnx;*.th;*.ckpt;*.safetensors;TimGM6mb.sf2;*.log;*.wav;*.mid;*.midi;*\gui;*\gui\*"

[Icons]
; 桌面图标
Name: "{userdesktop}\omip"; Filename: "{app}\omip.exe"; WorkingDir: "{app}"; Comment: "{cm:IconLaunchComment}"
; 开始菜单
Name: "{group}\omip"; Filename: "{app}\omip.exe"; WorkingDir: "{app}"; Comment: "{cm:IconLaunchComment}"
Name: "{group}\{cm:IconReconfigure}"; Filename: "powershell.exe"; Parameters: "-ExecutionPolicy Bypass -NoProfile -File ""{app}\bootstrap\setup.ps1"" -Reconfigure -Lang {code:GetLangCode}"; WorkingDir: "{app}"; Comment: "{cm:IconReconfigureComment}"
Name: "{group}\{cm:IconUninstall}"; Filename: "{uninstallexe}"; Comment: "{cm:IconUninstallComment}"

[Run]
; 1. 首次全新安装：按向导选择配置全新 .venv 运行环境
Filename: "{cmd}"; Parameters: "/c powershell.exe -NoLogo -ExecutionPolicy Bypass -NoProfile -File ""{app}\bootstrap\setup.ps1"" -GpuProfile {code:GetGpuProfile} -Mirror {code:GetMirror} -Lang {code:GetLangCode} -InstallOnly"; Description: "{cm:RunSetupEnv}"; StatusMsg: "{cm:RunSetupEnv}"; Flags: waituntilterminated skipifsilent; Check: IsFreshInstall
; 2. 无损覆盖安装 / 静默更新（/UPDATE=1）：保留已有 .venv 与 PyTorch，先跑 check_env.py --quiet，仅缺新增包时增量补装；若断网失败下次启动 omip.exe 自动续跑
Filename: "{cmd}"; Parameters: "/c """"{app}\.venv\Scripts\python.exe"""" """"{app}\bootstrap\check_env.py"""" --quiet || powershell.exe -NoLogo -ExecutionPolicy Bypass -NoProfile -File """"{app}\bootstrap\setup.ps1"""" -IncrementalUpdate -Lang {code:GetLangCode} -InstallOnly"; StatusMsg: "{cm:RunUpgradeSync}"; Flags: waituntilterminated runhidden; Check: IsUpgradeInstall
; 3. 常规图形安装完成后默认勾选“立即运行”
Filename: "{app}\omip.exe"; Description: "{cm:RunAppNow}"; Flags: postinstall nowait skipifsilent
; 4. 软件内一键静默更新（/SILENT /UPDATE=1）收尾自动重拉新版 omip.exe（沙盒验收可通过 /SKIPRELAUNCH=1 跳过拉窗）
Filename: "{app}\omip.exe"; Description: "{cm:RunAppNow}"; Flags: nowait; Check: ShouldAutoRelaunchAfterSilentUpdate

[UninstallDelete]
; 卸载时一并清理随包生成的运行环境与运行数据。全部使用 {app} 相对路径，因此无论安装到哪个目录都能完整删空
Type: filesandordirs; Name: "{app}\.venv"
Type: filesandordirs; Name: "{app}\.uv_python"
Type: filesandordirs; Name: "{app}\.uv_cache"
Type: filesandordirs; Name: "{app}\.cache"
Type: filesandordirs; Name: "{app}\.user_data"
Type: filesandordirs; Name: "{app}\__pycache__"
Type: filesandordirs; Name: "{app}\bootstrap"
Type: filesandordirs; Name: "{app}\src"
Type: filesandordirs; Name: "{app}\tasks"
Type: filesandordirs; Name: "{app}\output\stems"
Type: files; Name: "{app}\output\*_preview*.wav"
Type: dirifempty; Name: "{app}\output"
Type: dirifempty; Name: "{app}"
Type: filesandordirs; Name: "{%TEMP|{localappdata}\Temp}\MIDI AI Studio"

[Code]
var
  GpuPage: TWizardPage;
  GpuInfoLabel: TNewStaticText;
  GpuSubLabel: TNewStaticText;
  GpuPanel: TPanel;
  MirrorPanel: TPanel;
  GpuChoiceLabel: TNewStaticText;
  MirrorLabel: TNewStaticText;
  BottomHint: TNewStaticText;
  rCu128: TNewRadioButton;
  rCu124: TNewRadioButton;
  rRocm: TNewRadioButton;
  rXpu: TNewRadioButton;
  rCpu: TNewRadioButton;
  rCn: TNewRadioButton;
  rOfficial: TNewRadioButton;
  DetectedExisting: Boolean;
  DetectedDir: string;
  DetectedVersion: string;
  IsSameVersionInstall: Boolean;
  DirDetectNotice: TNewStaticText;

function GetLangCode(const Param: string): string;
var
  LangName: string;
begin
  LangName := LowerCase(ActiveLanguage);
  if LangName = 'english' then
    Result := 'en'
  else if LangName = 'chinesetraditional' then
    Result := 'zh-TW'
  else if LangName = 'japanese' then
    Result := 'ja'
  else if LangName = 'russian' then
    Result := 'ru'
  else
    Result := 'zh-CN';
end;

function IsWindows11OrLater: Boolean;
var
  Ver: TWindowsVersion;
begin
  GetWindowsVersionEx(Ver);
  Result := (Ver.Major > 10) or ((Ver.Major = 10) and (Ver.Build >= 22000));
end;

function IsUpgradeInstall: Boolean;
begin
  Result := FileExists(ExpandConstant('{app}\.venv\Scripts\python.exe'));
end;

function IsFreshInstall: Boolean;
begin
  Result := not IsUpgradeInstall;
end;

function IsSilentUpdate: Boolean;
begin
  Result := ExpandConstant('{param:UPDATE|0}') = '1';
end;

function ShouldAutoRelaunchAfterSilentUpdate: Boolean;
begin
  Result := IsSilentUpdate and (ExpandConstant('{param:SKIPRELAUNCH|0}') <> '1');
end;

function HasExplicitDirParam: Boolean;
var
  I: Integer;
  Arg: string;
begin
  Result := False;
  for I := 1 to ParamCount do
  begin
    Arg := UpperCase(Trim(ParamStr(I)));
    if Pos('/DIR=', Arg) = 1 then
    begin
      Result := True;
      Exit;
    end;
  end;
end;

function FormatVersionLabel(const Ver: string): string;
var
  V: string;
begin
  V := Trim(Ver);
  if V = '' then
    Result := CustomMessage('OldVersionFallback')
  else if (Pos('v', V) = 1) or (Pos('V', V) = 1) then
    Result := V
  else
    Result := 'v' + V;
end;

function IsValidOmipDir(const Dir: string): Boolean;
var
  Base: string;
begin
  Result := False;
  if (Dir = '') or (not DirExists(Dir)) then
    Exit;
  Base := AddBackslash(Dir);
  Result :=
    FileExists(Base + 'omip.exe') or
    FileExists(Base + 'main.py') or
    FileExists(Base + '.venv\Scripts\python.exe') or
    FileExists(Base + 'src\midi_ai\__init__.py');
end;

function ReadVersionFromInitPy(const AppDir: string): string;
var
  InitPath: string;
  Lines: TArrayOfString;
  I: Integer;
  Line: string;
  QPos1, QPos2: Integer;
  QuoteChar: string;
begin
  Result := '';
  InitPath := AddBackslash(AppDir) + 'src\midi_ai\__init__.py';
  if not FileExists(InitPath) then
    Exit;
  if not LoadStringsFromFile(InitPath, Lines) then
    Exit;
  for I := 0 to GetArrayLength(Lines) - 1 do
  begin
    Line := Trim(Lines[I]);
    if Pos('__version__', Line) = 1 then
    begin
      QuoteChar := '"';
      QPos1 := Pos('"', Line);
      if QPos1 = 0 then
      begin
        QuoteChar := '''';
        QPos1 := Pos('''', Line);
      end;
      if QPos1 > 0 then
      begin
        Delete(Line, 1, QPos1);
        QPos2 := Pos(QuoteChar, Line);
        if QPos2 > 1 then
        begin
          Result := Trim(Copy(Line, 1, QPos2 - 1));
          Exit;
        end;
      end;
    end;
  end;
end;

function TryReadInstallFromReg(const RootKey: Integer; const SubKey: string; var OutDir: string; var OutVersion: string): Boolean;
var
  RawDir: string;
  CandidateDir: string;
  RegVer: string;
begin
  Result := False;
  RawDir := '';
  if not RegQueryStringValue(RootKey, SubKey, 'Inno Setup: App Path', RawDir) then
    RawDir := '';
  if Trim(RawDir) = '' then
  begin
    if not RegQueryStringValue(RootKey, SubKey, 'InstallLocation', RawDir) then
      RawDir := '';
  end;
  CandidateDir := RemoveBackslashUnlessRoot(Trim(RawDir));
  if not IsValidOmipDir(CandidateDir) then
    Exit;

  RegVer := '';
  if not RegQueryStringValue(RootKey, SubKey, 'DisplayVersion', RegVer) then
    RegVer := '';
  RegVer := Trim(RegVer);
  if RegVer = '' then
    RegVer := ReadVersionFromInitPy(CandidateDir);

  OutDir := CandidateDir;
  OutVersion := RegVer;
  Result := True;
end;

function DetectExistingInstall(var OutDir: string; var OutVersion: string): Boolean;
begin
  OutDir := '';
  OutVersion := '';
  Result :=
    TryReadInstallFromReg(HKEY_CURRENT_USER, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{8F6C4B2E-1F2A-4C3D-9E8B-7A5D3C2B1A09}}_is1', OutDir, OutVersion) or
    TryReadInstallFromReg(HKEY_CURRENT_USER, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{8F6C4B2E-1F2A-4C3D-9E8B-7A5D3C2B1A09}_is1', OutDir, OutVersion) or
    TryReadInstallFromReg(HKEY_LOCAL_MACHINE, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{8F6C4B2E-1F2A-4C3D-9E8B-7A5D3C2B1A09}}_is1', OutDir, OutVersion) or
    TryReadInstallFromReg(HKEY_LOCAL_MACHINE, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{8F6C4B2E-1F2A-4C3D-9E8B-7A5D3C2B1A09}_is1', OutDir, OutVersion);
end;

function IsWebView2Installed: Boolean;
var
  Ver: string;
begin
  Ver := '';
  Result :=
    (RegQueryStringValue(HKEY_LOCAL_MACHINE, 'SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}', 'pv', Ver) and (Ver <> '') and (Ver <> '0.0.0.0')) or
    (RegQueryStringValue(HKEY_LOCAL_MACHINE, 'SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}', 'pv', Ver) and (Ver <> '') and (Ver <> '0.0.0.0')) or
    (RegQueryStringValue(HKEY_CURRENT_USER, 'Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}', 'pv', Ver) and (Ver <> '') and (Ver <> '0.0.0.0'));
end;

function InitializeSetup: Boolean;
begin
  Result := True;
  DetectedExisting := False;
  DetectedDir := '';
  DetectedVersion := '';
  IsSameVersionInstall := False;

  DetectedExisting := DetectExistingInstall(DetectedDir, DetectedVersion);
  IsSameVersionInstall := DetectedExisting and (DetectedVersion <> '') and (CompareText(Trim(DetectedVersion), '{#MyAppVersion}') = 0);

  if IsSameVersionInstall and (not WizardSilent) and (not IsSilentUpdate) and (not HasExplicitDirParam) then
  begin
    if MsgBox(FmtMessage(CustomMessage('SameVersionPrompt'), [FormatVersionLabel(DetectedVersion), DetectedDir]), mbConfirmation, MB_YESNO) = IDNO then
    begin
      Result := False;
      Exit;
    end;
  end;

  if (not IsWebView2Installed) and (not WizardSilent) then
  begin
    if MsgBox(CustomMessage('WebView2Prompt'), mbConfirmation, MB_YESNO) = IDNO then
      Result := False;
  end;
end;

function ShouldSkipPage(PageID: Integer): Boolean;
begin
  Result := False;
  if Assigned(GpuPage) and (PageID = GpuPage.ID) and IsUpgradeInstall then
    Result := True;
end;

// --- WMI 读取本机显卡名称 -------------------------------------------------
function GetVideoControllerNames: string;
var
  Locator: Variant;
  Services: Variant;
  ResultSet: Variant;
  Item: Variant;
  I: Integer;
begin
  Result := '';
  try
    Locator := CreateOleObject('WbemScripting.SWbemLocator');
    Services := Locator.ConnectServer('.', 'root\cimv2');
    ResultSet := Services.ExecQuery('SELECT Name FROM Win32_VideoController');
    for I := 0 to ResultSet.Count - 1 do
    begin
      Item := ResultSet.ItemIndex(I);
      if not (VarIsNull(Item.Name) or VarIsEmpty(Item.Name)) then
      begin
        if Result <> '' then
          Result := Result + ' / ';
        Result := Result + Item.Name;
      end;
    end;
  except
    Result := '';
  end;
end;

function HasRocmCapableAmd(const Names: string): Boolean;
var
  U: string;
begin
  U := UpperCase(Names);
  Result :=
    (Pos('RX 7', U) > 0) or (Pos('RX7', U) > 0) or
    (Pos('RX 9', U) > 0) or (Pos('RX9', U) > 0) or
    (Pos('RADEON PRO W7', U) > 0) or
    (Pos('AI MAX', U) > 0) or
    (Pos('RADEON 890M', U) > 0) or (Pos('RADEON 880M', U) > 0) or
    (Pos('RADEON 8050S', U) > 0) or (Pos('RADEON 8060S', U) > 0);
end;

// --- 依据显卡名称与 Windows 版本判定档位 ----------------------------------
// RTX 50 系 -> cu128；其他 NVIDIA -> cu124；
// Win11 (Build >= 22000) + AMD RX 7000/9000 -> rocm；Win10 下安全回退 cpu；
// Intel Arc/Core Ultra -> xpu；其余 -> cpu。
function DetectProfile(const Names: string): string;
var
  U: string;
begin
  Result := 'cpu';
  U := UpperCase(Names);
  if (Pos('RTX 50', U) > 0) or (Pos('GEFORCE RTX 50', U) > 0) then
    Result := 'cu128'
  else if (Pos('NVIDIA', U) > 0) or (Pos('GEFORCE', U) > 0)
       or (Pos('QUADRO', U) > 0) or (Pos('TITAN', U) > 0)
       or (Pos('GTX', U) > 0) or (Pos('RTX', U) > 0) then
    Result := 'cu124'
  else if HasRocmCapableAmd(Names) then
  begin
    if IsWindows11OrLater then
      Result := 'rocm'
    else
      Result := 'cpu';
  end
  else if (Pos('INTEL', U) > 0) and
          ((Pos('ARC', U) > 0) or
           ((Pos('GRAPHICS', U) > 0) and (Pos('UHD', U) = 0) and (Pos('HD GRAPHICS', U) = 0))) then
    Result := 'xpu';
end;

function GetGpuProfile(const Param: string): string;
begin
  if rCu128.Checked then
    Result := 'cu128'
  else if rCu124.Checked then
    Result := 'cu124'
  else if rRocm.Checked then
    Result := 'rocm'
  else if rXpu.Checked then
    Result := 'xpu'
  else
    Result := 'cpu';
end;

function GetMirror(const Param: string): string;
begin
  if rOfficial.Checked then
    Result := 'official'
  else
    Result := 'cn';
end;

procedure InitializeWizard();
var
  Names: string;
  Profile: string;
  Info: string;
  DetectMsg: string;
  NoticeTop: Integer;
  NoticeHeight: Integer;
  W: Integer;
  RadioH: Integer;
  LabelH: Integer;
  PreferCnMirror: Boolean;
begin
  if not HasExplicitDirParam then
  begin
    if DetectedExisting then
    begin
      WizardForm.DirEdit.Text := DetectedDir;
      if IsSameVersionInstall then
        DetectMsg := FmtMessage(CustomMessage('DetectSameVersionMsg'), [FormatVersionLabel(DetectedVersion), DetectedDir])
      else
        DetectMsg := FmtMessage(CustomMessage('DetectUpgradeMsg'), [FormatVersionLabel(DetectedVersion), DetectedDir]);

      WizardForm.WelcomeLabel2.Caption := WizardForm.WelcomeLabel2.Caption + #13#10#13#10 + DetectMsg;

      NoticeTop := WizardForm.DirEdit.Top + WizardForm.DirEdit.Height + ScaleY(12);
      NoticeHeight := WizardForm.DiskSpaceLabel.Top - NoticeTop - ScaleY(8);
      if NoticeHeight < ScaleY(44) then
        NoticeHeight := ScaleY(44);

      DirDetectNotice := TNewStaticText.Create(WizardForm);
      DirDetectNotice.Parent := WizardForm.DirEdit.Parent;
      DirDetectNotice.Left := WizardForm.DirEdit.Left;
      DirDetectNotice.Top := NoticeTop;
      DirDetectNotice.Width := WizardForm.SelectDirPage.Width - WizardForm.DirEdit.Left - ScaleX(12);
      DirDetectNotice.Height := NoticeHeight;
      DirDetectNotice.WordWrap := True;
      DirDetectNotice.Font.Style := [fsBold];
      DirDetectNotice.Font.Color := $00B85C00;
      DirDetectNotice.Caption := DetectMsg;
    end
    else
    begin
      WizardForm.DirEdit.Text := ExpandConstant('{localappdata}\Programs\omip');
    end;
  end;

  Names := GetVideoControllerNames();
  Profile := DetectProfile(Names);

  GpuPage := CreateCustomPage(wpSelectDir, CustomMessage('GpuPageTitle'), CustomMessage('GpuPageDesc'));
  W := GpuPage.Surface.Width;
  RadioH := ScaleY(24);
  LabelH := ScaleY(20);

  if Names <> '' then
    Info := FmtMessage(CustomMessage('GpuInfoDetected'), [Names])
  else
    Info := CustomMessage('GpuInfoMissing');

  GpuInfoLabel := TNewStaticText.Create(GpuPage);
  GpuInfoLabel.Parent := GpuPage.Surface;
  GpuInfoLabel.Left := ScaleX(12);
  GpuInfoLabel.Top := ScaleY(8);
  GpuInfoLabel.Width := W - ScaleX(24);
  GpuInfoLabel.Height := ScaleY(30);
  GpuInfoLabel.Caption := Info;
  GpuInfoLabel.WordWrap := True;

  GpuSubLabel := TNewStaticText.Create(GpuPage);
  GpuSubLabel.Parent := GpuPage.Surface;
  GpuSubLabel.Left := ScaleX(12);
  GpuSubLabel.Top := ScaleY(40);
  GpuSubLabel.Width := W - ScaleX(24);
  GpuSubLabel.Height := ScaleY(28);
  GpuSubLabel.WordWrap := True;
  if Profile = 'cu128' then
    GpuSubLabel.Caption := CustomMessage('GpuHintCu128')
  else if Profile = 'cu124' then
    GpuSubLabel.Caption := CustomMessage('GpuHintCu124')
  else if Profile = 'rocm' then
    GpuSubLabel.Caption := CustomMessage('GpuHintRocm')
  else if Profile = 'xpu' then
    GpuSubLabel.Caption := CustomMessage('GpuHintXpu')
  else if HasRocmCapableAmd(Names) and (not IsWindows11OrLater) then
    GpuSubLabel.Caption := CustomMessage('GpuHintRocmWin10')
  else
    GpuSubLabel.Caption := CustomMessage('GpuHintCpu');

  // ---- 容器 1：PyTorch 运行档位（5 个单选，组内互斥） ----
  GpuPanel := TPanel.Create(GpuPage);
  GpuPanel.Parent := GpuPage.Surface;
  GpuPanel.Left := ScaleX(12);
  GpuPanel.Top := ScaleY(70);
  GpuPanel.Width := W - ScaleX(24);
  GpuPanel.Height := ScaleY(162);
  GpuPanel.BevelOuter := bvNone;
  GpuPanel.Caption := '';

  GpuChoiceLabel := TNewStaticText.Create(GpuPage);
  GpuChoiceLabel.Parent := GpuPanel;
  GpuChoiceLabel.Left := ScaleX(10);
  GpuChoiceLabel.Top := ScaleY(4);
  GpuChoiceLabel.Width := GpuPanel.Width - ScaleX(20);
  GpuChoiceLabel.Height := LabelH;
  GpuChoiceLabel.Caption := CustomMessage('GpuChoiceCaption');
  GpuChoiceLabel.Font.Style := [fsBold];

  rCu128 := TNewRadioButton.Create(GpuPage);
  rCu128.Parent := GpuPanel;
  rCu128.Left := ScaleX(22);
  rCu128.Top := ScaleY(26);
  rCu128.Width := GpuPanel.Width - ScaleX(44);
  rCu128.Height := RadioH;
  rCu128.Caption := CustomMessage('RadioCu128');
  rCu128.Checked := Profile = 'cu128';

  rCu124 := TNewRadioButton.Create(GpuPage);
  rCu124.Parent := GpuPanel;
  rCu124.Left := ScaleX(22);
  rCu124.Top := ScaleY(50);
  rCu124.Width := GpuPanel.Width - ScaleX(44);
  rCu124.Height := RadioH;
  rCu124.Caption := CustomMessage('RadioCu124');
  rCu124.Checked := Profile = 'cu124';

  rRocm := TNewRadioButton.Create(GpuPage);
  rRocm.Parent := GpuPanel;
  rRocm.Left := ScaleX(22);
  rRocm.Top := ScaleY(74);
  rRocm.Width := GpuPanel.Width - ScaleX(44);
  rRocm.Height := RadioH;
  rRocm.Caption := CustomMessage('RadioRocm');
  rRocm.Checked := Profile = 'rocm';

  rXpu := TNewRadioButton.Create(GpuPage);
  rXpu.Parent := GpuPanel;
  rXpu.Left := ScaleX(22);
  rXpu.Top := ScaleY(98);
  rXpu.Width := GpuPanel.Width - ScaleX(44);
  rXpu.Height := RadioH;
  rXpu.Caption := CustomMessage('RadioXpu');
  rXpu.Checked := Profile = 'xpu';

  rCpu := TNewRadioButton.Create(GpuPage);
  rCpu.Parent := GpuPanel;
  rCpu.Left := ScaleX(22);
  rCpu.Top := ScaleY(122);
  rCpu.Width := GpuPanel.Width - ScaleX(44);
  rCpu.Height := RadioH;
  rCpu.Caption := CustomMessage('RadioCpu');
  rCpu.Checked := Profile = 'cpu';

  // ---- 容器 2：依赖下载源（2 个单选，组内互斥，与容器 1 完全隔离） ----
  MirrorPanel := TPanel.Create(GpuPage);
  MirrorPanel.Parent := GpuPage.Surface;
  MirrorPanel.Left := ScaleX(12);
  MirrorPanel.Top := ScaleY(234);
  MirrorPanel.Width := W - ScaleX(24);
  MirrorPanel.Height := ScaleY(84);
  MirrorPanel.BevelOuter := bvNone;
  MirrorPanel.Caption := '';

  MirrorLabel := TNewStaticText.Create(GpuPage);
  MirrorLabel.Parent := MirrorPanel;
  MirrorLabel.Left := ScaleX(10);
  MirrorLabel.Top := ScaleY(6);
  MirrorLabel.Width := MirrorPanel.Width - ScaleX(20);
  MirrorLabel.Height := LabelH;
  MirrorLabel.Caption := CustomMessage('MirrorCaption');
  MirrorLabel.Font.Style := [fsBold];

  PreferCnMirror := (LowerCase(ActiveLanguage) = 'chinesesimplified');

  rCn := TNewRadioButton.Create(GpuPage);
  rCn.Parent := MirrorPanel;
  rCn.Left := ScaleX(22);
  rCn.Top := ScaleY(28);
  rCn.Width := MirrorPanel.Width - ScaleX(44);
  rCn.Height := RadioH;
  rCn.Caption := CustomMessage('RadioMirrorCn');
  rCn.Checked := PreferCnMirror;

  rOfficial := TNewRadioButton.Create(GpuPage);
  rOfficial.Parent := MirrorPanel;
  rOfficial.Left := ScaleX(22);
  rOfficial.Top := ScaleY(54);
  rOfficial.Width := MirrorPanel.Width - ScaleX(44);
  rOfficial.Height := RadioH;
  rOfficial.Caption := CustomMessage('RadioMirrorOfficial');
  rOfficial.Checked := not PreferCnMirror;

  BottomHint := TNewStaticText.Create(GpuPage);
  BottomHint.Parent := GpuPage.Surface;
  BottomHint.Left := ScaleX(12);
  BottomHint.Top := ScaleY(322);
  BottomHint.Width := W - ScaleX(24);
  BottomHint.Height := ScaleY(28);
  BottomHint.WordWrap := True;
  BottomHint.Caption := CustomMessage('BottomHint');
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  UserDataDir: string;
  SettingsPath: string;
begin
  // 仅在全新交互式安装、且目标目录尚无 settings.json 时写入用户选择的向导语言；
  // 静默更新/重装绝不改动用户已有设置文件。
  if (CurStep = ssPostInstall) and (not WizardSilent) and (not IsSilentUpdate) and (not IsUpgradeInstall) then
  begin
    UserDataDir := ExpandConstant('{app}\.user_data');
    SettingsPath := UserDataDir + '\settings.json';
    if not FileExists(SettingsPath) then
    begin
      ForceDirectories(UserDataDir);
      SaveStringToFile(SettingsPath, '{"language": "' + GetLangCode('') + '"}' + #13#10, False);
    end;
  end;
end;
