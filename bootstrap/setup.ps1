# ============================================================================
# MIDI AI Studio 环境安装 / 增量修复脚本
#
# 用法（安装向导收尾自动调用）：
#   powershell -ExecutionPolicy Bypass -File bootstrap\setup.ps1 `
#       -GpuProfile cu128 -Mirror cn -InstallOnly
#
# 参数：
#   -GpuProfile  cu128 | cu124 | rocm | xpu | cpu | auto   显卡档位（auto 自动探测）
#   -Mirror      cn | official                下载源（cn = 国内加速镜像）
#   -InstallOnly                           只配置环境，不启动主程序
#   -Reconfigure                            强制按所选档重装 torch / torchaudio
#
# 特性：
#   * 兼容 Windows PowerShell 5.1（不使用 ?? / && / 三元表达式）。
#   * 优先使用随包 bin\uv.exe；缺失时回退 PATH 中的 uv。
#   * .venv 不存在时用 uv venv --python 3.12 自动准备独立 Python（无需预装）。
#   * 依据 check_env.py 的精确缺失清单做增量安装，已装齐的包不动。
#   * 结束前复验 check_env.py，必须退出码 0 才算成功。
#   * 全过程输出经 Start-Transcript 写入 <安装目录>\bootstrap\setup.log，
#     收尾统一转写为 UTF-8；uv / curl 不做输出重定向，实时进度条可见。
#   * UV_CACHE_DIR 固定为 <安装目录>\.uv_cache：中断/失败时保留以支持断点续传；
#   * 约 3.0 GB 的 torch wheel 用 curl.exe -C - 做字节级断点续传，
#     中断重开从断点继续，不重头下载。
#   * UV_PYTHON_INSTALL_DIR 固定为 <安装目录>\.uv_python，避开全局符号链接。
#   * install.lock 记录自身 $PID，异常退出由 try/finally + trap 自动清理；
#     启动器也会校验 PID 是否存活，死锁文件立即删除，绝不锁死。
#
# PyTorch 档位与下载源（实测结论，2026-11）：
#   * 清华 TUNA 的 mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/ 不存在（404），
#     若把它当 CUDA 主源，uv 会回落到 PyPI 并装上纯 CPU 版 torch —— 这正是
#     「N 卡机器装完显示 CPU 设备」的根因，已弃用该地址。
#   * 南京大学 mirror.nju.edu.cn/pytorch/whl/<profile> 实测完整提供
#     cu128 / cu124 的 torch、torchaudio 的 cp312 win_amd64 wheel。
#   * download.pytorch.org/whl/<profile> 作为兜底源。
#   * 安装后强制校验 torch.version.cuda 是否等于所选档位，不符则换源重装。
# ============================================================================

[CmdletBinding()]
param(
    [ValidateSet('cu128', 'cu124', 'rocm', 'xpu', 'cpu', 'auto')]
    [string]$GpuProfile = 'auto',

    [ValidateSet('cn', 'official')]
    [string]$Mirror = 'cn',

    [switch]$InstallOnly,

    [switch]$Reconfigure,

    [switch]$IncrementalUpdate,

    [ValidateSet('auto', 'zh-CN', 'zh-TW', 'en', 'ja', 'ru')]
    [string]$Lang = 'auto'
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

# 统一控制台输出编码为 UTF-8，避免中文错误信息在日志 / 失败弹窗里乱码
try {
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    $OutputEncoding = [System.Text.Encoding]::UTF8
} catch { }

# ---------------------------------------------------------------- 基础路径
$scriptDir = $PSScriptRoot
if (-not $scriptDir) {
    $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
}
$root = Split-Path -Parent $scriptDir
$venv = Join-Path $root '.venv'
$venvPython = Join-Path $venv 'Scripts\python.exe'
$checkScript = Join-Path $scriptDir 'check_env.py'

# ---------------------------------------------------------------- 多语言提示
function Resolve-SetupLang {
    param([string]$Requested)
    if ($Requested -and $Requested -ne 'auto') { return $Requested }
    $settingsFile = Join-Path $root '.user_data\settings.json'
    if (Test-Path -LiteralPath $settingsFile) {
        try {
            $cfg = Get-Content -LiteralPath $settingsFile -Raw | ConvertFrom-Json
            if ($cfg -and $cfg.language -in @('zh-CN', 'zh-TW', 'en', 'ja', 'ru')) {
                return [string]$cfg.language
            }
        } catch { }
    }
    try {
        $uiName = [System.Globalization.CultureInfo]::CurrentUICulture.Name.ToLowerInvariant()
        if ($uiName -match '^zh-(tw|hk|mo|hant)') { return 'zh-TW' }
        if ($uiName -match '^zh') { return 'zh-CN' }
        if ($uiName -match '^ja') { return 'ja' }
        if ($uiName -match '^ru') { return 'ru' }
        if ($uiName -match '^en') { return 'en' }
    } catch { }
    return 'zh-CN'
}

$script:SetupLang = Resolve-SetupLang $Lang

$script:SetupMsgs = @{
    'zh-CN' = @{
        'rocm_win10'       = '检测到 AMD RDNA 3/4 显卡（{0}），但当前系统为 Windows 10（ROCm 仅支持 Win11），已安全切换纯 CPU 模式。'
        'legacy_amd'       = '检测到 AMD RX 6000 或更早显卡（{0}）：Windows 官方 ROCm 7.2 仅支持 RX 7000/9000，已切换通用 CPU 模式。'
        'fallback_cpu_tip' = '未匹配 CUDA/ROCm/XPU，将使用通用 CPU 模式。'
        'dl_banner_title'  = '  正在下载显卡加速运行库（约 3.0 GB，支持断点续传）'
        'dl_banner_sub'    = '  下方将实时显示进度与网速；中途关闭窗口可从断点继续。'
        'gpu_fallback_cpu' = '实验性 {0} 加速运行库安装或校验未通过，自动降级为纯 CPU 版本保底安装（之后可在开始菜单“切换显卡或修复环境”重试）。'
        'torch_ok'         = 'torch 栈安装完成，档位 {0} 校验通过。'
        'torch_fail'       = 'torch / torchaudio 安装失败或版本不匹配（档位 {0}）。已尝试主源与备用源，请检查网络后重试，或改用 -Mirror official。'
        'torch_fail_cpu'   = '纯 CPU 版 torch / torchaudio 兜底安装失败，请检查网络连接后重试或改用 -Mirror official。'
        'recheck_start'    = '复验依赖完整性…'
        'recheck_fail'     = '复验仍未通过，环境未就绪。'
        'env_ready'        = '环境就绪：{0} 项依赖全部满足版本约束。'
        'launching_app'    = '启动 omip'
    }
    'zh-TW' = @{
        'rocm_win10'       = '偵測到 AMD RDNA 3/4 顯示卡（{0}），但目前為 Windows 10（ROCm 僅支援 Win11），已安全切換純 CPU 模式。'
        'legacy_amd'       = '偵測到 AMD RX 6000 或更早顯示卡（{0}）：Windows 官方 ROCm 7.2 僅支援 RX 7000/9000，已切換通用 CPU 模式。'
        'fallback_cpu_tip' = '未符合 CUDA/ROCm/XPU，將使用通用 CPU 模式。'
        'dl_banner_title'  = '  正在下載顯示卡加速執行庫（約 3.0 GB，支援斷點續傳）'
        'dl_banner_sub'    = '  下方將即時顯示進度與網速；中途關閉視窗可從斷點繼續。'
        'gpu_fallback_cpu' = '實驗性 {0} 加速環境安裝或驗證失敗，已自動降級為純 CPU 版保底安裝（稍後可在開始功能表重新切換）。'
        'torch_ok'         = 'torch 堆疊安裝完成，檔位 {0} 驗證通過。'
        'torch_fail'       = 'torch / torchaudio 安裝失敗（檔位 {0}）。請檢查網路後重試，或改用 -Mirror official。'
        'torch_fail_cpu'   = '純 CPU 版 torch / torchaudio 備援安裝失敗，請檢查網路連線後重試。'
        'recheck_start'    = '正在複驗相依套件完整性…'
        'recheck_fail'     = '複驗仍未通過，執行環境尚未就緒。'
        'env_ready'        = '環境就緒：{0} 項相依套件已全部滿足版本限制。'
        'launching_app'    = '啟動 omip'
    }
    'en' = @{
        'rocm_win10'       = 'Detected AMD RDNA 3/4 GPU ({0}) on Windows 10 (ROCm requires Windows 11); switched safely to CPU mode.'
        'legacy_amd'       = 'Detected older AMD GPU ({0}): Windows PyTorch ROCm 7.2 only supports RX 7000/9000; using CPU mode.'
        'fallback_cpu_tip' = 'No CUDA/ROCm/XPU profile matched; falling back to universal CPU mode.'
        'dl_banner_title'  = '  Downloading GPU acceleration runtime (~3.0 GB, resume supported)'
        'dl_banner_sub'    = '  Live progress is shown below; closing the window resumes from breakpoint next time.'
        'gpu_fallback_cpu' = 'Experimental {0} stack failed to install or verify; falling back to universal CPU mode (you can retry later from Start Menu).'
        'torch_ok'         = 'PyTorch stack ready and verified for profile: {0}.'
        'torch_fail'       = 'Failed to install torch/torchaudio for profile {0}. Check network and retry, or try -Mirror official.'
        'torch_fail_cpu'   = 'CPU fallback installation for torch/torchaudio also failed. Please check your network connection.'
        'recheck_start'    = 'Verifying environment dependencies...'
        'recheck_fail'     = 'Verification failed; environment is incomplete.'
        'env_ready'        = 'Environment ready: {0} required packages verified.'
        'launching_app'    = 'Launching omip'
    }
    'ja' = @{
        'rocm_win10'       = 'AMD RDNA 3/4 GPU ({0}) を検出しましたが Windows 10 環境のため (ROCm は Win11 必須)、安全のため CPU モードへ切り替えました。'
        'legacy_amd'       = '旧世代 AMD GPU ({0}) を検出しました。Windows 版 ROCm 7.2 は RX 7000/9000 のみ対応のため CPU モードを使用します。'
        'fallback_cpu_tip' = 'CUDA/ROCm/XPU 対象 GPU が見つからないため CPU モードを使用します。'
        'dl_banner_title'  = '  GPU アクセラレーション ライブラリをダウンロード中 (約 3.0 GB・レジューム対応)'
        'dl_banner_sub'    = '  下部に進捗と速度が表示されます。中断しても次回続きから再開します。'
        'gpu_fallback_cpu' = '実験的プロファイル {0} の導入または検証に失敗したため、汎用 CPU モードへ自動フォールバックします。'
        'torch_ok'         = 'PyTorch の導入と検証が完了しました (プロファイル: {0})。'
        'torch_fail'       = 'torch/torchaudio の導入に失敗しました ({0})。ネットワークを確認して再試行してください。'
        'torch_fail_cpu'   = 'CPU フォールバック版の torch/torchaudio 導入にも失敗しました。ネットワークをご確認ください。'
        'recheck_start'    = '依存関係の整合性を再検証しています…'
        'recheck_fail'     = '再検証に失敗しました。環境が整っていません。'
        'env_ready'        = '環境の準備が完了しました ({0} 個のパッケージを確認済み)。'
        'launching_app'    = 'omip を起動しています'
    }
    'ru' = @{
        'rocm_win10'       = 'Обнаружена AMD RDNA 3/4 ({0}) на Windows 10 (ROCm требует Win11); безопасно выбран режим CPU.'
        'legacy_amd'       = 'Обнаружена более старая AMD GPU ({0}): ROCm 7.2 на Windows поддерживает только RX 7000/9000; используется CPU.'
        'fallback_cpu_tip' = 'Поддерживаемый CUDA/ROCm/XPU не найден; используется универсальный режим CPU.'
        'dl_banner_title'  = '  Загрузка библиотек GPU-ускорения (~3.0 ГБ, с докачкой)'
        'dl_banner_sub'    = '  Ниже отображается прогресс; при закрытии окна загрузка продолжится с места остановки.'
        'gpu_fallback_cpu' = 'Экспериментальный профиль {0} не установился или не прошёл проверку; выполнен автоматический откат на CPU.'
        'torch_ok'         = 'PyTorch установлен и проверен для профиля: {0}.'
        'torch_fail'       = 'Не удалось установить torch/torchaudio для профиля {0}. Проверьте сеть и повторите попытку.'
        'torch_fail_cpu'   = 'Резервная установка CPU-версии torch/torchaudio также не удалась. Проверьте подключение к сети.'
        'recheck_start'    = 'Повторная проверка зависимостей…'
        'recheck_fail'     = 'Проверка не пройдена; среда не готова.'
        'env_ready'        = 'Среда готова: все {0} зависимостей проверены.'
        'launching_app'    = 'Запуск omip'
    }
}

function Get-Msg {
    param([string]$Key, [object[]]$FmtArgs = @())
    $langDict = $script:SetupMsgs[$script:SetupLang]
    if (-not $langDict) { $langDict = $script:SetupMsgs['zh-CN'] }
    $tpl = $langDict[$Key]
    if (-not $tpl) { $tpl = $script:SetupMsgs['zh-CN'][$Key] }
    if (-not $tpl) { return $Key }
    if ($FmtArgs -and $FmtArgs.Count -gt 0) {
        return ($tpl -f $FmtArgs)
    }
    return $tpl
}

# ---------------------------------------------------------------- 日志
# 用 Start-Transcript 把整段控制台输出（含 uv / curl 的实时进度条与网速）
# 记入 <安装目录>\bootstrap\setup.log。PS 5.1 的 transcript 是 UTF-16LE，
# 收尾时统一转写为 UTF-8（无 BOM），保证启动器弹窗里的中文不乱码。
$logPath = Join-Path $scriptDir 'setup.log'
$script:transcriptEnabled = $false
$script:utf8 = New-Object System.Text.UTF8Encoding($false)
try {
    Remove-Item -LiteralPath $logPath -Force -ErrorAction SilentlyContinue
    Start-Transcript -Path $logPath -Append -Force | Out-Null
    $script:transcriptEnabled = $true
} catch {
    $script:transcriptEnabled = $false
    try {
        if (-not (Test-Path -LiteralPath $logPath)) {
            New-Item -ItemType File -Path $logPath -Force | Out-Null
        }
    } catch { }
}

function Write-Log {
    param([string]$Message, [string]$Level = 'INFO')
    $line = '{0} [{1}] {2}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Level, $Message
    if ($script:transcriptEnabled) {
        # transcript 已记录 Write-Host 的输出，这里不再重复写同一文件
        Write-Host $line
        return
    }
    try {
        [System.IO.File]::AppendAllText($logPath, $line + "`r`n", $script:utf8)
    } catch {
        # 日志写不进去不影响安装主流程
    }
}

function Write-Info {
    param([string]$Message)
    $text = "[omip] $Message"
    Write-Host $text
    Write-Log $text 'INFO'
}

function Write-Warn2 {
    param([string]$Message)
    $text = "[omip][提示] $Message"
    Write-Host $text -ForegroundColor Yellow
    Write-Log $text 'WARN'
}

function Write-Fail {
    param([string]$Message)
    $text = "[omip][失败] $Message"
    Write-Host $text -ForegroundColor Red
    Write-Log $text 'FAIL'
}

function Exit-Fail {
    param([string]$Message)
    Write-Fail $Message
    Write-Log "日志文件：$logPath" 'FAIL'
    Release-SetupLock
    exit 1
}

# 释放单实例锁并清理 install.lock（进程退出时系统也会自动回收互斥锁）
function Release-SetupLock {
    if ($script:setupMutex) {
        try { $script:setupMutex.ReleaseMutex() } catch { }
        $script:setupMutex = $null
    }
    try {
        $lockFile = Join-Path $scriptDir 'install.lock'
        if (Test-Path -LiteralPath $lockFile) {
            Remove-Item -LiteralPath $lockFile -Force -ErrorAction SilentlyContinue
        }
    } catch { }
}

# 未预期异常同样先清锁再退出，绝不留下死锁文件把启动器挡在门外
trap {
    Release-SetupLock
    Write-Fail "安装过程出现未预期的错误：$($_.Exception.Message)"
    exit 1
}

# ---------------------------------------------------------------- 持久化缓存
# 全部放在安装目录内部：
#   * .uv_cache  —— 已下载完成的 wheel 缓存：中断/失败时保留用于断点续传，
#   * .uv_python —— 固定 uv 的 Python 安装目录，避免 uv 去动用户全局
#                    AppData\Roaming\uv\python\ 的符号链接（部分机器上会触发
#                    os error 448）；全部安装成功收尾后统一删除 .uv_cache 释放空间。
$uvCacheDir = Join-Path $root '.uv_cache'
$uvWheelsDir = Join-Path $uvCacheDir 'wheels'
$uvPythonDir = Join-Path $root '.uv_python'
foreach ($d in @($uvCacheDir, $uvWheelsDir, $uvPythonDir)) {
    if (-not (Test-Path -LiteralPath $d)) {
        New-Item -ItemType Directory -Path $d -Force | Out-Null
    }
}
$env:UV_CACHE_DIR = $uvCacheDir
$env:UV_PYTHON_INSTALL_DIR = $uvPythonDir
Write-Info "uv 缓存目录：$uvCacheDir"
Write-Info "uv Python 安装目录：$uvPythonDir"

Write-Log '==================== 运行开始 ====================' 'RUN'
Write-Log "参数：GpuProfile=$GpuProfile Mirror=$Mirror InstallOnly=$InstallOnly Reconfigure=$Reconfigure IncrementalUpdate=$IncrementalUpdate" 'RUN'

# ---------------------------------------------------------------- 单实例互斥
# 与启动器共用同一把全局锁：安装向导收尾、启动器自动补装、用户手工执行
# 三个入口任意时刻只允许一份在跑，第二份直接退出，避免 .venv 并发冲突。
$script:setupMutex = $null
try {
    $script:setupMutex = New-Object System.Threading.Mutex($false, 'Global\MIDI AI Studio Setup Lock')
    $gotLock = $script:setupMutex.WaitOne(0)
    if (-not $gotLock) {
        Write-Host '检测到另一段安装/补装流程正在进行，请等待当前安装窗口完成后再重试。'
        Write-Log '已有同类流程在运行，本次主动退出。' 'WARN'
        exit 0
    }
    Set-Content -LiteralPath (Join-Path $scriptDir 'install.lock') `
        -Value $PID -Encoding utf8 -ErrorAction SilentlyContinue
} catch {
    $script:setupMutex = $null
    Write-Warn2 "单实例锁不可用：$($_.Exception.Message)"
}

# 主流程整体包进 try / finally：正常结束、Exit-Fail、未预期异常三条路径
# 都会执行 finally，确保互斥锁被释放、install.lock 被删除。
try {

# 清空可能失效的代理设置：安装器由用户双击启动，可能继承浏览器 / 公司代理，
# 会把 pip / uv 的国内镜像请求绕到国外或超时。这里统一在进程内移除。
foreach ($name in @('HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy',
                    'NO_PROXY', 'no_proxy')) {
    if (Test-Path "Env:$name") {
        Remove-Item "Env:$name" -Force -ErrorAction SilentlyContinue
    }
}

if (-not (Test-Path $checkScript)) {
    Exit-Fail "找不到依赖检查脚本：$checkScript"
}

# ---------------------------------------------------------------- uv 定位
$uv = Join-Path $root 'bin\uv.exe'
if (-not (Test-Path $uv)) {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) { $uv = $cmd.Source }
}
if (-not $uv) {
    Exit-Fail "未找到 uv。请重新运行安装包，或手动执行：winget install astral-sh.uv"
}
Write-Info "使用 uv：$uv"

# ---------------------------------------------------------------- 下载源
$pypiIndexes = @(
    'https://pypi.org/simple',
    'https://mirrors.aliyun.com/pypi/simple'
)
if ($Mirror -eq 'cn') {
    $pypiIndexes = @(
        'https://mirrors.aliyun.com/pypi/simple',
        'https://pypi.tuna.tsinghua.edu.cn/simple',
        'https://pypi.mirrors.ustc.edu.cn/simple',
        'https://pypi.org/simple'
    )
}
$pypiIndex = $pypiIndexes[0]
# CUDA wheel 专用索引（与上面的 PyPI 索引分开，避免 CPU wheel 混入）
$torchIndexNju = 'https://mirror.nju.edu.cn/pytorch/whl'
$torchIndexOfficial = 'https://download.pytorch.org/whl'
$rocmWinIndex = 'https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/'
Write-Info "下载源：$Mirror（PyPI = $($pypiIndexes -join ' -> ')；GPU wheels = $torchIndexNju / $torchIndexOfficial / $rocmWinIndex）"

# ---------------------------------------------------------------- 虚拟环境
if (-not (Test-Path $venvPython)) {
    if ((Test-Path $venv) -and -not $Reconfigure) {
        Exit-Fail ".venv 已存在但缺少 Scripts\python.exe；请删除该目录后重试，或使用 -Reconfigure"
    }
    if (Test-Path $venv) {
        Write-Info "清理损坏的 .venv"
        Remove-Item $venv -Recurse -Force -ErrorAction SilentlyContinue
    }
    Write-Info "创建独立 Python 3.12 虚拟环境（无需预装 Python）"
    # 此处在 Invoke-Uv 定义之前执行，直接调用 uv；不做输出重定向，
    # 让 uv 的下载进度实时显示在控制台上。
    $venvOk = $false
    foreach ($py in @('3.12', '3.12.16')) {
        Write-Info "执行：uv venv --python $py $venv"
        & $uv venv --python $py $venv
        if ($LASTEXITCODE -eq 0) { $venvOk = $true; break }
        Write-Warn2 "uv venv --python $py 失败（退出码 $LASTEXITCODE），清理后重试…"
        if (Test-Path $venv) {
            Remove-Item $venv -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
    if (-not $venvOk) {
        Exit-Fail ("创建虚拟环境失败（已依次尝试 3.12 / 3.12.16）。" +
                   "请确认网络可访问 Python 构建源，或手工安装 Python 3.12 后重试。")
    }
}
if (-not (Test-Path $venvPython)) {
    Exit-Fail "虚拟环境创建完成但仍缺少：$venvPython"
}

# ---------------------------------------------------------------- 显卡档位
# 遍历所有显示适配器（而不是只取第一块）：机器上可能同时存在
# 「GameViewer Virtual Display Adapter」等虚拟适配器与 NVIDIA 独显，
# 必须逐块判断、按优先级取最强匹配，避免只读到虚拟适配器就判成 cpu。
function Get-VideoControllerNames {
    $names = @()
    $items = $null
    try {
        $items = @(Get-CimInstance -ClassName Win32_VideoController -ErrorAction Stop)
    } catch {
        try {
            $items = @(Get-WmiObject -Class Win32_VideoController -ErrorAction Stop)
        } catch {
            Write-Warn2 "读取显卡信息失败：$($_.Exception.Message)"
            return $names
        }
    }
    foreach ($item in $items) {
        if ($item.Name) { $names += ([string]$item.Name).Trim() }
    }
    return $names
}

function Resolve-GpuProfile {
    param([string[]]$Names)

    # 第一优先级：任意适配器命中 RTX 50 系 -> cu128
    foreach ($n in $Names) {
        if ($n -match 'RTX\s*50') { return 'cu128' }
    }
    # 第二优先级：任意适配器是 NVIDIA/GeForce/Quadro/TITAN/GTX/RTX -> cu124
    foreach ($n in $Names) {
        if ($n -match 'NVIDIA|GeForce|Quadro|TITAN|GTX|RTX') { return 'cu124' }
    }
    # 第三优先级：Win11 (Build >= 22000) + AMD RDNA 3/4 显卡 -> rocm
    $osBuild = 0
    try { $osBuild = [int][System.Environment]::OSVersion.Version.Build } catch { $osBuild = 0 }
    foreach ($n in $Names) {
        if ($n -match 'RX\s*7\d{3}|RX\s*9\d{3}|Radeon\s+PRO\s+W7\d{3}|Radeon\s+8[89]0M|Radeon\s+80[56]0S|AI\s*Max') {
            if ($osBuild -ge 22000) {
                return 'rocm'
            }
            Write-Warn2 (Get-Msg 'rocm_win10' @($n))
            return 'cpu'
        }
    }
    # 第四优先级：Intel Arc / Core Ultra 显卡（排除老 HD/UHD 6xx/7xx）-> xpu
    foreach ($n in $Names) {
        if ($n -match 'Intel.*Arc' -or ($n -match 'Intel.*Graphics' -and $n -notmatch 'UHD|HD\s*Graphics')) {
            return 'xpu'
        }
    }
    # 老款 AMD RX 6000 及以下 / Vega 显卡专项引导（ROCm Windows 仅支持 RX 7000/9000）
    foreach ($n in $Names) {
        if ($n -match 'AMD|Radeon') {
            Write-Warn2 (Get-Msg 'legacy_amd' @($n))
            return 'cpu'
        }
    }
    Write-Info (Get-Msg 'fallback_cpu_tip')
    return 'cpu'
}

$resolvedProfile = $GpuProfile
if ($resolvedProfile -eq 'auto') {
    $gpuNames = @(Get-VideoControllerNames)
    if ($gpuNames.Count -gt 0) {
        $resolvedProfile = Resolve-GpuProfile $gpuNames
        Write-Info "检测到显示适配器：$($gpuNames -join ' / ') → 选择档位 $resolvedProfile"
    } else {
        $resolvedProfile = 'cpu'
        Write-Info "未检测到显示适配器，选择档位 cpu"
    }
} else {
    Write-Info "使用指定档位：$resolvedProfile"
    if ($resolvedProfile -eq 'rocm') {
        $manualBuild = 0
        try { $manualBuild = [int][System.Environment]::OSVersion.Version.Build } catch { $manualBuild = 0 }
        if ($manualBuild -gt 0 -and $manualBuild -lt 22000) {
            Write-Warn2 (Get-Msg 'rocm_win10' @('AMD GPU'))
            $resolvedProfile = 'cpu'
        }
    }
}

# ---------------------------------------------------------------- uv 执行封装
# 刻意不做任何输出重定向：uv 默认写 stderr，一旦被 2>&1 管道接管，uv 会
# 判定自己不在 TTY 上而隐藏进度条。直连控制台能让用户看到实时下载进度，
# 日志由 Start-Transcript 统一记录。
function Invoke-Uv {
    param([Parameter(ValueFromRemainingArguments = $true)] [object[]]$UvArgs)

    # 展平嵌套数组并过滤空项：防止 PS 5.1 把 `@($arr)` 整体强转为单个带空格字符串
    # （如 '--extra-index-url https://... --index-strategy unsafe-best-match'）导致 uv 退出码 2。
    $flatArgs = New-Object System.Collections.Generic.List[string]
    foreach ($item in $UvArgs) {
        if ($null -eq $item) { continue }
        if ($item -is [System.Array]) {
            foreach ($sub in $item) {
                if ($null -ne $sub -and "$sub" -ne '') {
                    [void]$flatArgs.Add([string]$sub)
                }
            }
        } elseif ("$item" -ne '') {
            [void]$flatArgs.Add([string]$item)
        }
    }
    $argArray = $flatArgs.ToArray()

    Write-Info "执行：uv $($argArray -join ' ')"
    # uv 会把 "Using Python ... environment at: ..." 之类提示写 stderr。
    # PS 5.1 把原生 stderr 行包成 ErrorRecord，而脚本头部 $ErrorActionPreference
    # = 'Stop' 会让第一行提示直接升级为终止错误，安装根本不会执行。这里临时
    # 降级为 Continue；成败仍由 $LASTEXITCODE 判定，失败照旧被上层 Exit-Fail 捕获。
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $uv @argArray
        $script:uvExit = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    Write-Log "uv 退出码：$($script:uvExit)"
}

function Invoke-UvPip {
    param(
        [string[]]$Packages,
        [string[]]$Extra = @()
    )
    for ($i = 0; $i -lt $pypiIndexes.Count; $i++) {
        $idx = $pypiIndexes[$i]
        $uvArgs = @('pip', 'install', '--python', $venvPython, '--index-url', $idx)
        if ($Extra) { $uvArgs += $Extra }
        if ($Packages) { $uvArgs += $Packages }
        Invoke-Uv @uvArgs
        if ($script:uvExit -eq 0) { return }
        if ($i -lt ($pypiIndexes.Count - 1)) {
            Write-Warn2 "PyPI 源 $idx 安装失败（退出码 $($script:uvExit)），自动切换备用源重试…"
        }
    }
}

# ---------------------------------------------------------------- torch 校验
# 探测代码一律写入临时 .py 文件执行，绝不使用 `python -c $code`：
# Windows PowerShell 5.1 的原生命令参数传递会直接吃掉变量内嵌的双引号
# （'{"cuda": "12.8"}' 传到 python.exe 会变成 '{cuda: 12.8}'），python 随即
# 抛 SyntaxError: unterminated string literal 并以退出码 1 结束。
# 旧实现只看到 $LASTEXITCODE != 0 就打印一句「torch 尚未安装或无法导入」，
# 既误判又整段吞掉了真实报错（stderr 合并进来的是 ErrorRecord，被
# `$_ -is [string]` 过滤掉）。现在的做法：
#   * 代码落临时文件，彻底绕开 PS 5.1 的引号剥离缺陷；
#   * python 把结构化结果写进独立 JSON 文件，stdout/stderr 仅用于诊断；
#   * 退出码非 0、结果缺失、import 抛异常三种情况都会把退出码与完整
#     stdout/stderr 原文写进 setup.log，不再有任何吞报错路径。
function New-TorchProbeFiles {
    $dir = Join-Path $env:TEMP 'MIDI AI Studio'
    if (-not (Test-Path -LiteralPath $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
    $stamp = [guid]::NewGuid().ToString('N')
    return @{
        Py  = (Join-Path $dir ("torch_probe_{0}.py" -f $stamp))
        Out = (Join-Path $dir ("torch_probe_{0}.json" -f $stamp))
    }
}

function Get-TorchInfo {
    $files = New-TorchProbeFiles

    $src = @'
import json, sys, traceback

out_path = sys.argv[1]
payload = {"ok": False, "version": "", "cuda": "", "hip": "", "xpu": False, "devices": 0, "error": ""}
try:
    import torch
    payload["ok"] = True
    payload["version"] = torch.__version__
    payload["cuda"] = torch.version.cuda or ""
    payload["hip"] = getattr(torch.version, "hip", None) or ""
    try:
        xpu_mod = getattr(torch, "xpu", None)
        payload["xpu"] = bool(xpu_mod is not None and xpu_mod.is_available())
    except BaseException:
        payload["xpu"] = False
    try:
        if payload["xpu"]:
            payload["devices"] = int(torch.xpu.device_count())
        elif torch.cuda.is_available():
            payload["devices"] = int(torch.cuda.device_count())
        else:
            payload["devices"] = 0
    except BaseException:
        payload["devices"] = 0
except BaseException:
    payload["error"] = traceback.format_exc()

with open(out_path, "w", encoding="utf-8") as fh:
    fh.write(json.dumps(payload))
'@

    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $raw = @()
    $invoked = $false
    try {
        [System.IO.File]::WriteAllText($files.Py, $src, (New-Object System.Text.UTF8Encoding($false)))
        $invoked = $true
        $raw = @(& $venvPython $files.Py $files.Out 2>&1 | ForEach-Object { $_.ToString() })
    } catch {
        $raw = @("PowerShell 调用异常：$($_.Exception.Message)")
    } finally {
        $ErrorActionPreference = $prev
    }
    $exitCode = -1
    if ($invoked) { $exitCode = $LASTEXITCODE }
    $text = (($raw -join "`r`n").Trim())

    $info = $null
    if (Test-Path -LiteralPath $files.Out) {
        try { $info = (Get-Content -LiteralPath $files.Out -Raw | ConvertFrom-Json) } catch { $info = $null }
    }

    # 禁止吞报错：任何失败路径都记录退出码 + 完整 stdout/stderr 原文
    if ($exitCode -ne 0) {
        Write-Log ("torch 探测失败：python.exe 退出码 $exitCode。" +
                   "stdout/stderr 原文：`n" +
                   $(if ($text) { $text } else { '(无任何输出)' })) 'FAIL'
    }
    if (-not $info) {
        if ($exitCode -eq 0) {
            Write-Log ("torch 探测未产出可解析结果（退出码 0）。" +
                       "stdout/stderr 原文：`n" +
                       $(if ($text) { $text } else { '(无任何输出)' })) 'FAIL'
        }
    } elseif (-not $info.ok) {
        Write-Log "import torch 抛异常：`n$($info.error)" 'FAIL'
    }

    foreach ($f in @($files.Py, $files.Out)) {
        Remove-Item -LiteralPath $f -Force -ErrorAction SilentlyContinue
    }
    $probeDir = Split-Path -Parent $files.Py
    if ((Test-Path -LiteralPath $probeDir) -and
        ((Get-ChildItem -Force -LiteralPath $probeDir -ErrorAction SilentlyContinue).Count -eq 0)) {
        Remove-Item -LiteralPath $probeDir -Force -ErrorAction SilentlyContinue
    }

    if (-not $info -or (-not $info.ok)) { return $null }
    return $info
}

# 校验当前已装的 torch 是否与所选档位匹配（CPU 档只要求能导入）。
function Test-TorchProfile {
    param([string]$Profile)

    $info = Get-TorchInfo
    if (-not $info) { return $false }

    if ($Profile -eq 'cpu') {
        Write-Info "已安装 torch（CUDA='$($info.cuda)', HIP='$($info.hip)', XPU=$($info.xpu)），CPU 档位无需独显。"
        return $true
    }

    if ($Profile -eq 'rocm') {
        if ("$($info.hip)" -ne '' -or "$($info.version)" -match 'rocm') {
            Write-Info "已安装 AMD ROCm 版 torch ($($info.version), HIP=$($info.hip))，可用设备 $($info.devices)。"
            return $true
        }
        Write-Warn2 "已安装的 torch 非 ROCm 构建（version='$($info.version)'），将切换 ROCm 源重装。"
        return $false
    }

    if ($Profile -eq 'xpu') {
        if ("$($info.version)" -match '\+xpu' -or $info.xpu) {
            Write-Info "已安装 Intel XPU 版 torch ($($info.version))，可用设备 $($info.devices)。"
            return $true
        }
        Write-Warn2 "已安装的 torch 非 Intel XPU 构建（version='$($info.version)'），将切换 XPU 源重装。"
        return $false
    }

    $want = '12.8'
    if ($Profile -eq 'cu124') { $want = '12.4' }
    if ("$($info.cuda)" -eq $want) {
        Write-Info "已安装 torch 的 CUDA 版本为 $($info.cuda)，可用设备数 $($info.devices)，与档位 $Profile 匹配。"
        return $true
    }
    Write-Warn2 "已安装的 torch CUDA 版本为 '$($info.cuda)'，与所选档位 $Profile（需要 CUDA $want）不符，将重装。"
    return $false
}

# ---------------------------------------------------------------- 大文件断点续传
# torch 的 CUDA wheel 约 3.0 GB。用 Windows 自带 curl.exe 的 -C - 做字节级
# 断点续传：中途中断后重开，从已下载的字节继续，不重头下载；
# 已完整下载的包常驻 .uv_cache\wheels，跨次安装直接复用。
function Get-IndexPage {
    param([string]$Url)

    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $resp = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 60
        return "$($resp.Content)"
    } catch {
        Write-Log "获取索引页失败：$Url -> $($_.Exception.Message)" 'WARN'
        return $null
    } finally {
        $ErrorActionPreference = $prev
    }
}

# 从 CUDA simple 索引页解析匹配 cp312-win_amd64 的 torch wheel 直链
function Get-TorchWheelUrl {
    param([string]$Profile, [string]$Version, [string]$Index = '')

    if ($Index) {
        $base = "$($Index.TrimEnd('/'))/torch/"
    } elseif ($Mirror -eq 'official') {
        $base = "$torchIndexOfficial/$Profile/torch/"
    } else {
        $base = "$torchIndexNju/$Profile/torch/"
    }
    $html = Get-IndexPage $base
    if (-not $html) { return $null }

    # 索引页 href 形如
    #   /pytorch/whl/cu128/torch-2.7.1%2Bcu128-cp312-cp312-win_amd64.whl#sha256=...
    # 末尾的 #sha256=... 片段必须排除在 URL 之外，否则 curl 会 404
    $pattern = 'href="([^"]*?torch-' + [regex]::Escape($Version) + '(?:%2B|\+)' +
               $Profile + '-cp312-cp312-win_amd64\.whl)(?:#[^"]*)?"'
    $m = [regex]::Match($html, $pattern, 'IgnoreCase')

    # 兜底：遍历全部 .whl href，按完整文件名过滤（对页面结构差异更宽容）
    if (-not $m.Success) {
        foreach ($h in [regex]::Matches($html, 'href="([^"]*?\.whl)(?:#[^"]*)?"', 'IgnoreCase')) {
            $name = $h.Groups[1].Value
            if ($name -match [regex]::Escape("torch-$Version+$Profile-cp312-cp312-win_amd64.whl")) {
                $m = $h
                break
            }
        }
    }
    if (-not $m.Success) { return $null }

    $href = $m.Groups[1].Value
    if ($href -match '^https?://') { return $href }
    $uri = New-Object Uri($base)
    return (New-Object Uri($uri, $href)).AbsoluteUri
}

# 用 HEAD 探测远端文件总大小（用于区分「已下完」与「下到一半」）
function Get-RemoteSize {
    param([string]$Url)

    $curlExe = (Get-Command curl.exe -ErrorAction SilentlyContinue).Source
    if (-not $curlExe) { $curlExe = 'curl.exe' }
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $out = & $curlExe -sIL --retry 2 $Url
    } catch {
        return -1
    } finally {
        $ErrorActionPreference = $prev
    }
    $sizes = [regex]::Matches((@($out) -join "`n"), 'Content-Length:\s*(\d+)', 'IgnoreCase')
    if ($sizes.Count -gt 0) {
        return [long]$sizes[$sizes.Count - 1].Groups[1].Value
    }
    return -1
}

# 断点续传下载 torch wheel 到本地缓存；返回 $true 表示本地包可用
function Save-TorchWheelResume {
    param([string]$Url, [string]$DestPath)

    $curlExe = (Get-Command curl.exe -ErrorAction SilentlyContinue).Source
    if (-not $curlExe) { $curlExe = 'curl.exe' }

    $dir = Split-Path -Parent $DestPath
    if (-not (Test-Path -LiteralPath $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }

    $total = Get-RemoteSize $Url
    $existing = 0
    if (Test-Path -LiteralPath $DestPath) {
        $existing = (Get-Item -LiteralPath $DestPath).Length
    }

    if ($existing -gt 0 -and $total -gt 0 -and $existing -ge $total) {
        Write-Info ("已存在完整的 torch 安装包（{0:N1} MB），跳过下载。" -f ($existing / 1MB))
        return $true
    }
    if ($existing -gt 0) {
        Write-Info ("检测到未下完的 torch 安装包（{0:N1} MB），将从断点继续下载。" -f ($existing / 1MB))
    }

    Write-Host ''
    Write-Host '============================================================'
    Write-Host (Get-Msg 'dl_banner_title')
    Write-Host (Get-Msg 'dl_banner_sub')
    Write-Host '============================================================'
    Write-Host ''
    Write-Info "执行：curl.exe -fL -C - --retry 3 --progress-bar -o `"$DestPath`" `"$Url`""

    # -C - 让 curl 从已下载字节处续传；不做任何输出重定向，进度条直连控制台
    & $curlExe -fL -C - --retry 3 --progress-bar -o $DestPath $Url
    if ($LASTEXITCODE -ne 0) {
        # 拿不到远端大小时，若文件仍在且未被截短，保守当作已完整交给 uv 校验
        if ($total -lt 0 -and $existing -gt 0 -and (Test-Path -LiteralPath $DestPath) -and
            ((Get-Item -LiteralPath $DestPath).Length -ge $existing)) {
            Write-Warn2 "curl 续传失败但本地文件未损坏，交给 uv 做完整性校验。"
            return $true
        }
        Write-Warn2 "curl 下载失败（退出码 $LASTEXITCODE），删除残缺文件并回退常规安装。"
        Remove-Item -LiteralPath $DestPath -Force -ErrorAction SilentlyContinue
        return $false
    }
    if ((-not (Test-Path -LiteralPath $DestPath)) -or
        ((Get-Item -LiteralPath $DestPath).Length -le 0)) {
        Write-Warn2 "curl 下载未产出有效文件，回退常规安装。"
        return $false
    }
    Write-Info ("torch 安装包已就绪（{0:N1} MB）：{1}" -f `
                ((Get-Item -LiteralPath $DestPath).Length / 1MB), $DestPath)
    return $true
}

# 安装 torch / torchaudio：CUDA 档用带 +cuXXX 后缀的精确版本号，
# 从根本上排除 PyPI 的纯 CPU wheel；装完再校验一次，不符就换下一个源。
function Install-TorchStack {
    param([string]$Profile, [switch]$ForceReinstall)

    if ($Profile -eq 'rocm') {
        Write-Info "安装 AMD ROCm Windows PyTorch 运行库（$rocmWinIndex）"
        $rocmSdkPkgs = @('rocm_sdk_core', 'rocm_sdk_devel', 'rocm_sdk_libraries_custom', 'torch==2.9.1+rocm7.2.1', 'torchaudio==2.9.1+rocm7.2.1')
        $uvArgs = @('pip', 'install', '--python', $venvPython, '--find-links', $rocmWinIndex, '--extra-index-url', $pypiIndex, '--index-strategy', 'unsafe-best-match', '--reinstall-package', 'torch', '--reinstall-package', 'torchaudio') + $rocmSdkPkgs
        Invoke-Uv @uvArgs
        if ($script:uvExit -eq 0 -and (Test-TorchProfile 'rocm')) { return $true }
        Write-Warn2 "ROCm 精确版本安装失败，尝试自动适配最新版本…"
        $uvArgs2 = @('pip', 'install', '--python', $venvPython, '--find-links', $rocmWinIndex, '--extra-index-url', $pypiIndex, '--index-strategy', 'unsafe-best-match', '--reinstall-package', 'torch', '--reinstall-package', 'torchaudio', 'rocm_sdk_core', 'rocm_sdk_devel', 'rocm_sdk_libraries_custom', 'torch', 'torchaudio')
        Invoke-Uv @uvArgs2
        return ($script:uvExit -eq 0 -and (Test-TorchProfile 'rocm'))
    }

    $torchSpec = 'torch'
    $taSpec = 'torchaudio'
    $torchVersion = ''
    if ($Profile -eq 'cu128') {
        $torchVersion = '2.7.1'
        $torchSpec = 'torch==2.7.1+cu128'
        $taSpec = 'torchaudio==2.7.1+cu128'
    } elseif ($Profile -eq 'cu124') {
        $torchVersion = '2.6.0'
        $torchSpec = 'torch==2.6.0+cu124'
        $taSpec = 'torchaudio==2.6.0+cu124'
    } elseif ($Profile -eq 'xpu') {
        $torchVersion = '2.9.1'
        $torchSpec = 'torch==2.9.1+xpu'
        $taSpec = 'torchaudio==2.9.1+xpu'
    }

    $indexes = @()
    $extra = @()
    if ($Profile -eq 'cpu') {
        $indexes += $pypiIndexes
    } else {
        if ($Mirror -eq 'cn') {
            $indexes += "$torchIndexNju/$Profile"
        }
        $indexes += "$torchIndexOfficial/$Profile"
        # torch 的依赖（filelock/sympy/networkx/nvidia-* 等）从 PyPI 镜像补齐
        $extra = @('--extra-index-url', $pypiIndex, '--index-strategy', 'unsafe-best-match')
    }

    # 单源内部的安装动作：先把约 3.0 GB 的 torch wheel 断点续传进本地缓存，
    # 成功就直接装本地包；解析直链失败或下载失败都自动回退到常规 uv 安装。
    # $ReinstallArgs 由调用方按轮次注入（第 2 轮起强制重装，见下方说明）。
    function Install-TorchFromIndex {
        param([string]$Index, [string[]]$ReinstallArgs)

        $usedLocalWheel = $false
        if ($torchVersion -ne '') {
            $wheelUrl = Get-TorchWheelUrl -Profile $Profile -Version $torchVersion -Index $Index
            if ($wheelUrl) {
                $wheelName = Split-Path -Leaf $wheelUrl
                $wheelName = [System.Uri]::UnescapeDataString($wheelName)
                $wheelPath = Join-Path $uvWheelsDir $wheelName
                if (Save-TorchWheelResume -Url $wheelUrl -DestPath $wheelPath) {
                    Write-Info "从本地缓存安装 torch：$wheelPath"
                    # 本地 torch wheel 只装 torch，刻意不带 --reinstall-package：
                    # 否则 uv 会顺手把 torchaudio 也按 PyPI 源重装成纯 CPU 版。
                    Invoke-UvPip -Packages @($wheelPath)
                    if ($script:uvExit -eq 0) {
                        # 必须先拼成一维数组再用 @taArgs splat：在 PS 5.1 中把 `@($extra)`
                        # 直接作为位置参数传给 ValueFromRemainingArguments，会把整组参数
                        # 压成一个含空格的字符串，触发 uv 参数解析失败（退出码 2）。
                        $taArgs = @('pip', 'install', '--python', $venvPython, '--index-url', $Index)
                        if ($extra) { $taArgs += $extra }
                        if ($ReinstallArgs) { $taArgs += $ReinstallArgs }
                        $taArgs += $taSpec
                        Invoke-Uv @taArgs
                    }
                    if ($script:uvExit -eq 0) { $usedLocalWheel = $true }
                } else {
                    Write-Warn2 "本地 wheel 不可用，回退到常规 uv 安装。"
                }
            } else {
                Write-Warn2 "未能从索引页解析 torch wheel 直链，回退到常规 uv 安装。"
            }
        }

        if (-not $usedLocalWheel) {
            $uvArgs = @('pip', 'install', '--python', $venvPython, '--index-url', $Index)
            if ($extra) { $uvArgs += $extra }
            if ($ReinstallArgs) { $uvArgs += $ReinstallArgs }
            $uvArgs += @($torchSpec, $taSpec)
            Invoke-Uv @uvArgs
        }
        return ($script:uvExit -eq 0)
    }

    $indexList = @($indexes)
    $sawSuccess = $false
    for ($i = 0; $i -lt $indexList.Count; $i++) {
        $index = $indexList[$i]
        $reinstallArgs = @()
        if ($ForceReinstall -or ($i -gt 0)) {
            # 关键修复：uv 只要看到 site-packages 里已有 torch / torchaudio 的
            # （可能残缺的）元数据，就会判定「已满足」并秒退 0，换源重试或降级 CPU 根本
            # 不会真正落地新 wheel。因此显式强制重装这两个包。
            $reinstallArgs = @('--reinstall-package', 'torch',
                               '--reinstall-package', 'torchaudio')
            if ($i -gt 0) {
                Write-Info ("第 $($i + 1) 轮：上一轮校验未通过，" +
                            "本轮以 --reinstall-package torch/torchaudio 强制重装。")
            }
        }
        Write-Info "安装 torch 栈（$Profile），源：$index"

        if (-not (Install-TorchFromIndex -Index $index -ReinstallArgs $reinstallArgs)) {
            Write-Warn2 "从 $index 安装失败（退出码 $($script:uvExit)），尝试下一个源…"
            continue
        }
        $sawSuccess = $true
        if (Test-TorchProfile $Profile) { return $true }
        Write-Warn2 "从 $index 装完的 torch 仍不是 CUDA $Profile，尝试下一个源…"
    }

    # 兜底：所有源都返回过退出码 0，却始终校验不过 —— 正是「uv 认为已安装、
    # 秒退 0，但实际装的是残缺包 / 纯 CPU 版」的典型特征。此时无视已安装
    # 状态，用最后一个源再强制重装一次并复验，避免被错误的满意度判断糊弄过去。
    if ($sawSuccess -and $indexList.Count -gt 0) {
        $lastIndex = $indexList[$indexList.Count - 1]
        Write-Warn2 "各源均提示成功但校验仍未通过，强制重装 $lastIndex 后复验…"
        if (Install-TorchFromIndex -Index $lastIndex `
                -ReinstallArgs @('--reinstall-package', 'torch',
                                  '--reinstall-package', 'torchaudio')) {
            if (Test-TorchProfile $Profile) { return $true }
        }
    }
    return $false
}

function Get-EnvReport {
    # check_env.py 的 stdout 被管道捕获时按控制台代码页(GBK)输出，PS 5.1 用
    # [Console]::OutputEncoding(UTF-8) 解码会得到 U+FFFD 乱码；强制 stdio 为
    # UTF-8，保证写入 setup.log 的中文报错原文可读。
    $prevIoEnc = $env:PYTHONIOENCODING
    $env:PYTHONIOENCODING = 'utf-8'
    try {
        $raw = & $venvPython $checkScript --json
    } finally {
        if ($null -eq $prevIoEnc) {
            Remove-Item Env:PYTHONIOENCODING -ErrorAction SilentlyContinue
        } else {
            $env:PYTHONIOENCODING = $prevIoEnc
        }
    }
    if ($LASTEXITCODE -eq 2) {
        Exit-Fail "check_env.py 自身运行失败，无法解析缺失清单"
    }
    $text = ($raw -join "`n")
    return (ConvertFrom-Json $text)
}

$report = Get-EnvReport
$problemNames = @()
foreach ($item in $report.problems) { $problemNames += [string]$item.name }
if ($problemNames.Count -gt 0) {
    Write-Info "检测到 $($problemNames.Count) 项缺失 / 版本不符：$($problemNames -join ', ')"
} else {
    Write-Info "依赖自检全部通过"
}

function Test-Problems {
    param([string[]]$Names)
    foreach ($n in $Names) {
        if ($problemNames -contains $n) { return $true }
    }
    return $false
}

$torchOkNow = Test-TorchProfile $resolvedProfile
$torchNeeded = (-not $torchOkNow) -or (Test-Problems @('torch', 'torchaudio'))
if ($Reconfigure -and -not $IncrementalUpdate) {
    $torchNeeded = $true
}
if ($IncrementalUpdate -and $torchOkNow) {
    Write-Info "增量更新模式：现有 CUDA/CPU PyTorch 环境已满足，跳过重装 torch"
    $torchNeeded = $false
}
if ($torchNeeded) {
    $torchInstalledOk = Install-TorchStack $resolvedProfile
    if (-not $torchInstalledOk) {
        if ($resolvedProfile -in @('rocm', 'xpu')) {
            Write-Warn2 (Get-Msg 'gpu_fallback_cpu' @($resolvedProfile))
            $resolvedProfile = 'cpu'
            if (-not (Install-TorchStack 'cpu' -ForceReinstall)) {
                Exit-Fail (Get-Msg 'torch_fail_cpu')
            }
        } else {
            Exit-Fail (Get-Msg 'torch_fail' @($resolvedProfile))
        }
    }
    Write-Info (Get-Msg 'torch_ok' @($resolvedProfile))
} else {
    Write-Info "torch / torchaudio 已满足档位要求，跳过（-Reconfigure 可强制重装）"
}

# 防坑顺序：先固定版本的基础包，再装无依赖锁定包，最后是其余库。
$pinned = @()
if (Test-Problems @('setuptools')) { $pinned += 'setuptools==80.9.0' }
if ($pinned.Count -gt 0) {
    Write-Info "安装锁定依赖：$($pinned -join ' ')"
    Invoke-UvPip -Packages $pinned
    if ($script:uvExit -ne 0) { Exit-Fail "安装 $($pinned -join ' ') 失败" }
}

if (Test-Problems @('transkun')) {
    Write-Info "安装 transkun==2.0.1（--no-deps，避免拉入冲突依赖）"
    Invoke-UvPip -Packages @('transkun==2.0.1') -Extra @('--no-deps')
    if ($script:uvExit -ne 0) { Exit-Fail "安装 transkun 失败" }
}

# 转写 / 分离引擎的运行时子依赖：transkun 以 --no-deps 安装，其真实导入链
# （ModelTransformer→Evaluation→mir_eval、transcribe→moduleconf、readAudio→pydub）
# 以及 Aria-AMT 权重读取（safetensors）所需的子依赖在此补齐。
# 注意：transkun 声明的 ncls 只在训练 / 绘图路径惰性导入，且官方只发 macOS /
# Linux wheel（Windows 需 MSVC 源码编译），运行时不 import，故不纳入清单。
$engineDeps = @()
foreach ($name in @('moduleconf', 'mir-eval', 'pydub', 'pyyaml', 'tqdm', 'safetensors')) {
    if (Test-Problems @($name)) { $engineDeps += $name }
}
if ($engineDeps.Count -gt 0) {
    Write-Info "安装引擎子依赖：$($engineDeps -join ' ')"
    Invoke-UvPip -Packages $engineDeps
    if ($script:uvExit -ne 0) { Exit-Fail "安装 $($engineDeps -join ' ') 失败" }
}

# PySide6 / Qt 已于 v1.0.0 正式退场（前端改用 Tauri 2 WebView2），此处不再安装 Qt 运行时。

$rest = @()
foreach ($name in @('demucs', 'einops', 'fastapi', 'uvicorn', 'websockets',
                    'cryptography', 'mido', 'pretty_midi', 'tinysoundfont',
                    'scipy', 'librosa', 'soundfile', 'soxr')) {
    if (Test-Problems @($name)) {
        if ($name -eq 'uvicorn') { $rest += 'uvicorn[standard]' } else { $rest += $name }
    }
}
if ($rest.Count -gt 0) {
    Write-Info "安装其余依赖：$($rest -join ' ')"
    Invoke-UvPip -Packages $rest
    if ($script:uvExit -ne 0) { Exit-Fail "安装 $($rest -join ' ') 失败" }
}

# rotary-embedding-torch 以 --no-deps 安装，严防回落 PyPI 覆盖已安装的 CUDA 版 torch
if (Test-Problems @('rotary-embedding-torch')) {
    Write-Info "安装 rotary-embedding-torch（--no-deps，保护现有 torch）"
    Invoke-UvPip -Packages @('rotary-embedding-torch') -Extra @('--no-deps')
    if ($script:uvExit -ne 0) { Exit-Fail "安装 rotary-embedding-torch 失败" }
}

# ---------------------------------------------------------------- 复验
Write-Info (Get-Msg 'recheck_start')
$final = Get-EnvReport
if (-not $final.ok) {
    foreach ($item in $final.problems) {
        Write-Fail "$($item.name): $($item.detail)"
    }
    Exit-Fail (Get-Msg 'recheck_fail')
}
foreach ($warn in $final.warnings) {
    Write-Warn2 "$($warn.name): $($warn.detail)"
}
Write-Info (Get-Msg 'env_ready' @($final.installed_count))

# 仅在「依赖安装 + CUDA 校验 + 复验」全部通过的成功收尾处释放 uv 下载缓存；
# 安装中途失败或用户中断时不会走到这里，.uv_cache 继续保留以支持断点续传。
if (Test-Path -LiteralPath $uvCacheDir) {
    Remove-Item -LiteralPath $uvCacheDir -Recurse -Force -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath $uvCacheDir) {
        Write-Warn2 "清理 uv 下载缓存失败：$uvCacheDir 仍存在（不影响本次安装结果）。"
    } else {
        Write-Info "已释放 uv 下载缓存：$uvCacheDir"
    }
}

Write-Log '==================== 运行结束（成功） ====================' 'RUN'
} finally {
    # 正常结束 / Exit-Fail / 未预期异常都会走到这里：停掉 transcript，把
    # PS 5.1 的 UTF-16LE 日志转写为 UTF-8，然后释放互斥锁、删除 install.lock。
    if ($script:transcriptEnabled) {
        try { Stop-Transcript | Out-Null } catch { }
        try {
            $logText = [System.IO.File]::ReadAllText($logPath)
            [System.IO.File]::WriteAllText($logPath, $logText, $script:utf8)
        } catch {
            Write-Log "日志转写 UTF-8 失败：$($_.Exception.Message)" 'WARN'
        }
        $script:transcriptEnabled = $false
    }
    Release-SetupLock
}

if (-not $InstallOnly) {
    $launcher = Join-Path $root 'omip.exe'
    if (-not (Test-Path $launcher)) {
        $launcher = Join-Path $root '糯米谱.exe'
    }
    if (-not (Test-Path $launcher)) {
        $launcher = Join-Path $root 'MIDI AI Studio.exe'
    }
    if (Test-Path $launcher) {
        Write-Info (Get-Msg 'launching_app')
        Start-Process $launcher
    } else {
        Write-Warn2 "未找到启动器 $launcher，请手动运行。"
    }
}
exit 0
