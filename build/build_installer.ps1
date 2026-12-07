# omip v1.1.1 安装包构建脚本（Vite 前端 + Tauri 2 Rust 宿主 + Inno Setup 6）
#
# 用法：
#   powershell -ExecutionPolicy Bypass -File build\build_installer.ps1
#   powershell -ExecutionPolicy Bypass -File build\build_installer.ps1 -UvPath C:\tools\uv.exe
#
# 流程：
#   1) 构建 React + Vite 前端（frontend/dist）与 Tauri 2 Rust 宿主（src-tauri/target/release/omip.exe）；
#   2) 拷贝合法文件到暂存目录 build\_installer_stage（排除 __pycache__、旧 PySide6 gui\、
#      模型权重 *.pt/*.pth/*.onnx/*.th/*.ckpt/*.safetensors、TimGM6mb.sf2、开发日志）；
#   3) 调用 ISCC.exe 编译出 dist_installer\omip_Setup.exe；
#   4) 生成 dist_installer\omip_Setup.exe.sha256 与 dist_installer\latest.json。

param(
    [string]$UvPath = "",
    [string]$Version = "1.1.1",
    [string]$DownloadBaseUrl = "https://github.com/licawaca/omip/releases/download",
    [string]$SigningKeyPath = "",
    [string]$ReleaseNotes = "",
    [switch]$KeepStage,
    [switch]$SkipFrontendBuild,
    [switch]$SkipRustBuild
)

$ErrorActionPreference = "Stop"
$previousEap = $ErrorActionPreference

# ---------------------------------------------------------------- 路径与清理
$scriptDir = $PSScriptRoot
if (-not $scriptDir) { $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path }
$scriptDir = [System.IO.Path]::GetFullPath($scriptDir)
$root = [System.IO.Path]::GetFullPath((Split-Path -Parent $scriptDir))
$stage = [System.IO.Path]::GetFullPath((Join-Path $scriptDir "_installer_stage"))

if ((Split-Path -Parent $stage) -ne $scriptDir) {
    throw "暂存目录校验失败：$stage"
}

foreach ($name in @("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
                    "NO_PROXY", "no_proxy")) {
    Set-Item -Path "Env:$name" -Value "" -ErrorAction SilentlyContinue
}

# 注入用户态 Node.js / Cargo / llvm-mingw 到 PATH
$extraPaths = @()
$cargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
if (Test-Path -LiteralPath $cargoBin) { $extraPaths += $cargoBin }
$mingwBin = Join-Path $env:USERPROFILE ".local\opt\mingw\bin"
if (Test-Path -LiteralPath $mingwBin) { $extraPaths += $mingwBin }
$nodeOptRoot = Join-Path $env:USERPROFILE ".local\opt"
$nodeCandidates = Get-ChildItem (Join-Path $nodeOptRoot "node-*") -Directory -ErrorAction SilentlyContinue |
    Sort-Object Name -Descending
foreach ($nd in $nodeCandidates) {
    $extraPaths += $nd.FullName
    break
}
if ($extraPaths.Count -gt 0) {
    $env:PATH = ($extraPaths -join ";") + ";" + $env:PATH
}

$frontendDir = Join-Path $root "frontend"
$tauriDir = Join-Path $root "src-tauri"
$tauriExe = Join-Path $tauriDir "target\release\omip.exe"
$webviewDll = Join-Path $tauriDir "target\release\WebView2Loader.dll"
$icon = Join-Path $root "src\midi_ai\resources\icons\app_icon.ico"
$iss = Join-Path $scriptDir "installer.iss"
$distDir = Join-Path $root "dist_installer"
$setupExe = Join-Path $distDir "omip_Setup.exe"
$shaFile = Join-Path $distDir "omip_Setup.exe.sha256"
$latestJsonFile = Join-Path $distDir "latest.json"

foreach ($required in @($frontendDir, $tauriDir, $icon, $iss)) {
    if (-not (Test-Path -LiteralPath $required)) {
        throw "缺少必要目录或文件：$required"
    }
}

# ---------------------------------------------------------------- [1/4] 构建前端与 Tauri 2 宿主
Write-Host "=== [1/4] 构建 Vite 前端与 Tauri 2 Rust 宿主 ===" -ForegroundColor Cyan

if (-not $SkipFrontendBuild) {
    $npmCmd = Get-Command npm.cmd -ErrorAction SilentlyContinue
    if (-not $npmCmd) { $npmCmd = Get-Command npm -ErrorAction SilentlyContinue }
    if (-not $npmCmd) { throw "找不到 npm，请先安装 Node.js LTS。" }
    Push-Location $frontendDir
    try {
        & $npmCmd.Source run typecheck
        if ($LASTEXITCODE -ne 0) { throw "前端 typecheck 失败（exit $LASTEXITCODE）" }
        & $npmCmd.Source run build
        if ($LASTEXITCODE -ne 0) { throw "前端 Vite build 失败（exit $LASTEXITCODE）" }
    } finally {
        Pop-Location
    }
    Write-Host "  [OK] 前端产物构建完成 (frontend\dist)" -ForegroundColor Green
}

if (-not $SkipRustBuild) {
    $distIndex = Join-Path $frontendDir "dist\index.html"
    if (-not (Test-Path -LiteralPath $distIndex -PathType Leaf)) {
        throw "未找到前端打包产物：$distIndex，请先构建前端或不要跳过前端构建。"
    }
    $cargoExe = Get-Command cargo.exe -ErrorAction SilentlyContinue
    if (-not $cargoExe) { throw "找不到 cargo.exe，请先安装 Rust 工具链。" }
    Push-Location $tauriDir
    try {
        & $cargoExe.Source build --release --features custom-protocol
        if ($LASTEXITCODE -ne 0) { throw "Tauri 2 cargo build --release 失败（exit $LASTEXITCODE）" }
    } finally {
        Pop-Location
    }
}

if (-not (Test-Path -LiteralPath $tauriExe -PathType Leaf)) {
    throw "未找到 Tauri 编译产物：$tauriExe"
}
$exeSize = (Get-Item -LiteralPath $tauriExe).Length
Write-Host ("  [OK] omip.exe ({0:N2} MB)" -f ($exeSize / 1MB)) -ForegroundColor Green

# ---------------------------------------------------------------- [2/4] 暂存发布内容
Write-Host ""
Write-Host "=== [2/4] 拷贝随包文件到暂存目录 ===" -ForegroundColor Cyan

if (Test-Path -LiteralPath $stage) {
    Remove-Item -LiteralPath $stage -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $stage | Out-Null

Copy-Item -LiteralPath $tauriExe -Destination (Join-Path $stage "omip.exe") -Force
Write-Host "  [OK]   omip.exe" -ForegroundColor Green

if (-not (Test-Path -LiteralPath $webviewDll -PathType Leaf)) {
    $wvCandidate = Get-ChildItem (Join-Path $tauriDir "target\release\build") -Recurse -Filter "WebView2Loader.dll" -ErrorAction SilentlyContinue |
        Where-Object { $_.DirectoryName -match '[\\/]x64$' } |
        Select-Object -First 1 -ExpandProperty FullName
    if ($wvCandidate) { $webviewDll = $wvCandidate }
}
if (Test-Path -LiteralPath $webviewDll -PathType Leaf) {
    Copy-Item -LiteralPath $webviewDll -Destination (Join-Path $stage "WebView2Loader.dll") -Force
    Write-Host "  [OK]   WebView2Loader.dll <- $webviewDll" -ForegroundColor Green
}

# 独立 uv.exe：优先参数 -UvPath，其次仓库 bin\uv.exe，再次系统 PATH
$uvSrc = $null
$uvCandidates = @()
if ($UvPath) { $uvCandidates += $UvPath }
$uvCandidates += (Join-Path $root "bin\uv.exe")
$uvCandidates += (Join-Path $env:USERPROFILE ".local\bin\uv.exe")
$uvOnPath = Get-Command uv.exe -ErrorAction SilentlyContinue
if ($uvOnPath) { $uvCandidates += $uvOnPath.Source }
foreach ($candidate in $uvCandidates) {
    if ($candidate -and (Test-Path -LiteralPath $candidate -PathType Leaf)) { $uvSrc = $candidate; break }
}
if ($uvSrc) {
    New-Item -ItemType Directory -Force -Path (Join-Path $stage "bin") | Out-Null
    Copy-Item -LiteralPath $uvSrc -Destination (Join-Path $stage "bin\uv.exe") -Force
    Write-Host "  [OK]   bin\uv.exe <- $uvSrc" -ForegroundColor Green
} else {
    Write-Host "  [警告] 未找到 uv.exe；setup.ps1 将回退使用系统 PATH 或镜像下载 uv。" -ForegroundColor Yellow
}

# 可选 GGUF 原生 Sidecar 与桥接脚本（若存在则随包暂存）
$ggufBin = Join-Path $root "bin\omip-muscriptor-gguf.exe"
if (Test-Path -LiteralPath $ggufBin -PathType Leaf) {
    New-Item -ItemType Directory -Force -Path (Join-Path $stage "bin") | Out-Null
    Copy-Item -LiteralPath $ggufBin -Destination (Join-Path $stage "bin\omip-muscriptor-gguf.exe") -Force
    Write-Host "  [OK]   bin\omip-muscriptor-gguf.exe" -ForegroundColor Green
}
$bridgeSrc = Join-Path $root "native\muscriptor-gguf-sidecar\omip_sidecar_bridge.py"
if (Test-Path -LiteralPath $bridgeSrc -PathType Leaf) {
    $stageNative = Join-Path $stage "native\muscriptor-gguf-sidecar"
    New-Item -ItemType Directory -Force -Path $stageNative | Out-Null
    Copy-Item -LiteralPath $bridgeSrc -Destination (Join-Path $stageNative "omip_sidecar_bridge.py") -Force
    Write-Host "  [OK]   native\muscriptor-gguf-sidecar\omip_sidecar_bridge.py" -ForegroundColor Green
}

foreach ($rel in @("main.py", "LICENSE", "THIRD_PARTY_LICENSES.md")) {
    $src = Join-Path $root $rel
    if (Test-Path -LiteralPath $src -PathType Leaf) {
        Copy-Item -LiteralPath $src -Destination (Join-Path $stage $rel) -Force
        Write-Host "  [OK]   $rel" -ForegroundColor Green
    } else {
        throw "缺少必要文件：$src"
    }
}

New-Item -ItemType Directory -Force -Path (Join-Path $stage "bootstrap") | Out-Null
foreach ($rel in @("check_env.py", "setup.ps1")) {
    $src = Join-Path $root "bootstrap\$rel"
    if (-not (Test-Path -LiteralPath $src -PathType Leaf)) { throw "缺少 bootstrap\$rel" }
    Copy-Item -LiteralPath $src -Destination (Join-Path $stage "bootstrap\$rel") -Force
    Write-Host "  [OK]   bootstrap\$rel" -ForegroundColor Green
}

# 可选内置 WebView2 Bootstrapper（存在则一并暂存供 Win10 离线/半离线补装）
$wvBoot = Join-Path $root "bootstrap\MicrosoftEdgeWebview2Setup.exe"
if (Test-Path -LiteralPath $wvBoot -PathType Leaf) {
    Copy-Item -LiteralPath $wvBoot -Destination (Join-Path $stage "bootstrap\MicrosoftEdgeWebview2Setup.exe") -Force
    Write-Host "  [OK]   bootstrap\MicrosoftEdgeWebview2Setup.exe" -ForegroundColor Green
}

# src\（源码与资源，严格排除旧 PySide6 gui 目录与模型/缓存文件）
$ErrorActionPreference = "Continue"
$roboArgs = @((Join-Path $root "src"), (Join-Path $stage "src"),
              "/E", "/XD", "__pycache__", "gui",
              "/XF", "*.pyc", "*.pyo", "*.pt", "*.pth", "*.onnx", "*.th",
              "*.ckpt", "*.safetensors", "TimGM6mb.sf2", "*.log",
              "*.wav", "*.mid", "*.midi",
              "/NFL", "/NDL", "/NJH", "/NJS", "/NP")
& robocopy @roboArgs | Out-Null
$roboExit = $LASTEXITCODE
$ErrorActionPreference = $previousEap
if ($roboExit -ge 8) { throw "robocopy src 失败（exit $roboExit）" }
$srcCount = (Get-ChildItem -LiteralPath (Join-Path $stage "src") -Recurse -File -ErrorAction SilentlyContinue).Count
Write-Host "  [OK]   src\（$srcCount 个文件，已排除 gui\ 与权重）" -ForegroundColor Green

# ---------------------------------------------------------------- [3/4] 内容校验
Write-Host ""
Write-Host "=== [3/4] 暂存内容校验 ===" -ForegroundColor Cyan

$errors = New-Object System.Collections.Generic.List[string]
$mustHave = @(
    "omip.exe",
    "main.py",
    "LICENSE",
    "THIRD_PARTY_LICENSES.md",
    "bootstrap\check_env.py",
    "bootstrap\setup.ps1",
    "src\midi_ai\server\app.py",
    "src\midi_ai\core\task_runner.py",
    "src\midi_ai\core\updater.py",
    "src\midi_ai\resources\icons\app_icon.ico",
    "src\midi_ai\resources\fonts\MuseScore_General.sf3"
)
foreach ($rel in $mustHave) {
    $p = Join-Path $stage $rel
    if (Test-Path -LiteralPath $p -PathType Leaf) {
        Write-Host "  [OK]   $rel" -ForegroundColor Green
    } else {
        Write-Host "  [缺失] $rel" -ForegroundColor Red
        $errors.Add("缺少文件：$rel")
    }
}

$forbidden = @()
$forbidden += Get-ChildItem -LiteralPath $stage -Recurse -File -ErrorAction SilentlyContinue |
    Where-Object { $_.Extension -in ".pt", ".pth", ".onnx", ".th", ".ckpt", ".safetensors" }
$forbidden += Get-ChildItem -LiteralPath $stage -Recurse -Directory -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -in "__pycache__", ".venv", "gui" }
$forbidden += Get-ChildItem -LiteralPath $stage -Recurse -File -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -eq "TimGM6mb.sf2" }
foreach ($item in $forbidden) {
    $relName = $item.FullName.Substring($stage.Length + 1)
    Write-Host "  [不应存在] $relName" -ForegroundColor Red
    $errors.Add("存在违禁文件或目录：$relName")
}

$totalSize = (Get-ChildItem -LiteralPath $stage -Recurse -File -ErrorAction SilentlyContinue |
              Measure-Object -Property Length -Sum).Sum
Write-Host ("  暂存合计：{0:N1} MB" -f ($totalSize / 1MB))

if ($errors.Count -gt 0) {
    throw ("暂存内容校验失败：`n  " + ($errors -join "`n  "))
}
Write-Host "  [OK]   必需文件齐全，旧 GUI 与违禁权重已排除" -ForegroundColor Green

# ---------------------------------------------------------------- [4/4] 编译安装包与生成校验清单
Write-Host ""
Write-Host "=== [4/4] 编译安装包并生成校验文件 ===" -ForegroundColor Cyan

$iscc = $null
$isccCandidates = @(
    "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
    "C:\Program Files\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
)
$isccOnPath = Get-Command ISCC.exe -ErrorAction SilentlyContinue
if ($isccOnPath) { $isccCandidates = @($isccOnPath.Source) + $isccCandidates }
foreach ($candidate in $isccCandidates) {
    if ($candidate -and (Test-Path -LiteralPath $candidate -PathType Leaf)) { $iscc = $candidate; break }
}
if (-not $iscc) {
    throw "未检测到 Inno Setup 6 (ISCC.exe)"
}

# installer.iss 与自定义语言文件必须保留 UTF-8 BOM
foreach ($bomTarget in @($iss, (Join-Path $scriptDir "languages\ChineseTraditional.isl"))) {
    if (Test-Path -LiteralPath $bomTarget -PathType Leaf) {
        $bytes = [System.IO.File]::ReadAllBytes($bomTarget)
        if (-not ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF)) {
            $bom = [byte[]](0xEF, 0xBB, 0xBF)
            [System.IO.File]::WriteAllBytes($bomTarget, $bom + $bytes)
            Write-Host "  [OK]   已为 $(Split-Path -Leaf $bomTarget) 补齐 UTF-8 BOM" -ForegroundColor Green
        }
    }
}

New-Item -ItemType Directory -Force -Path $distDir | Out-Null

Write-Host "  ISCC: $iscc"
$ErrorActionPreference = "Continue"
& $iscc ('"' + $iss + '"')
$isccExit = $LASTEXITCODE
$ErrorActionPreference = $previousEap
if ($isccExit -ne 0) { throw "ISCC.exe 编译失败（exit $isccExit）" }

if (-not (Test-Path -LiteralPath $setupExe -PathType Leaf)) {
    throw "ISCC 报告成功但未生成：$setupExe"
}

$setupItem = Get-Item -LiteralPath $setupExe
$sha256 = (Get-FileHash -LiteralPath $setupExe -Algorithm SHA256).Hash.ToLowerInvariant()
[System.IO.File]::WriteAllText($shaFile, "$sha256  omip_Setup.exe`n", [System.Text.UTF8Encoding]::new($false))

$notesText = $ReleaseNotes
if (-not $notesText) {
    $notesText = "omip v${Version}：5语言安装包与启动器（简中/英/繁中/日/俄）、N/A/I显卡安全匹配与CPU兜底、BS-RoFormer 6轨/4轨、MuScriptor Large 低显存适配与多项工作台修复"
}

$manifestObj = [ordered]@{
    version      = $Version
    download_url = "$DownloadBaseUrl/v$Version/omip_Setup.exe"
    sha256       = $sha256
    size         = $setupItem.Length
    notes        = $notesText
    signature    = ""
}
$jsonText = $manifestObj | ConvertTo-Json -Depth 4
[System.IO.File]::WriteAllText($latestJsonFile, $jsonText + "`n", [System.Text.UTF8Encoding]::new($false))

# 查找 Ed25519 发布私钥并自动签发 latest.json（严格使用内置公钥自校验）
$privB64 = ""
$privSource = ""
if ($SigningKeyPath) {
    if (-not (Test-Path -LiteralPath $SigningKeyPath -PathType Leaf)) {
        throw "指定的私钥文件不存在：$SigningKeyPath"
    }
    $privB64 = ([System.IO.File]::ReadAllText($SigningKeyPath)).Trim()
    $privSource = $SigningKeyPath
} elseif ($env:OMIP_RELEASE_PRIVATE_KEY_B64) {
    $privB64 = $env:OMIP_RELEASE_PRIVATE_KEY_B64.Trim()
    $privSource = "env:OMIP_RELEASE_PRIVATE_KEY_B64"
} else {
    $defaultKeyFile = Join-Path $env:USERPROFILE ".omip_release_keys\ed25519_private_key.b64"
    if (Test-Path -LiteralPath $defaultKeyFile -PathType Leaf) {
        $privB64 = ([System.IO.File]::ReadAllText($defaultKeyFile)).Trim()
        $privSource = $defaultKeyFile
    }
}

$pyVenv = Join-Path $root ".venv\Scripts\python.exe"
$pyExec = if (Test-Path -LiteralPath $pyVenv -PathType Leaf) { $pyVenv } else { "python" }
if ($privB64) {
    $env:OMIP_TMP_PRIV_B64 = $privB64
    $env:OMIP_TMP_SRC_DIR = Join-Path $root "src"
    $env:OMIP_TMP_MANIFEST = $latestJsonFile
    try {
        & $pyExec -c @"
import json, os, pathlib, sys
sys.path.insert(0, os.environ['OMIP_TMP_SRC_DIR'])
from midi_ai.core.updater import sign_manifest, verify_manifest_signature
p = pathlib.Path(os.environ['OMIP_TMP_MANIFEST'])
data = json.loads(p.read_text(encoding='utf-8'))
signed = sign_manifest(data, os.environ['OMIP_TMP_PRIV_B64'])
if not verify_manifest_signature(signed):
    raise SystemExit('Ed25519 signature self-check failed against RELEASE_ED25519_PUBLIC_KEY_B64')
p.write_text(json.dumps(signed, ensure_ascii=False, indent=4) + '\n', encoding='utf-8')
"@
        if ($LASTEXITCODE -ne 0) {
            throw "latest.json Ed25519 签名或自校验失败（exit $LASTEXITCODE）"
        }
        Write-Host "  [OK]   已使用 $privSource 签发 latest.json 并通过内置公钥自校验" -ForegroundColor Green
    } finally {
        Remove-Item Env:OMIP_TMP_PRIV_B64 -ErrorAction SilentlyContinue
        Remove-Item Env:OMIP_TMP_SRC_DIR -ErrorAction SilentlyContinue
        Remove-Item Env:OMIP_TMP_MANIFEST -ErrorAction SilentlyContinue
    }
} else {
    Write-Host "  [警告] 未找到 Ed25519 发布私钥，latest.json 的 signature 为空（请先签发后再发布）" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "=== 完成 ===" -ForegroundColor Green
Write-Host "  安装包：  $setupExe"
Write-Host ("  体积：    {0:N2} MB" -f ($setupItem.Length / 1MB))
Write-Host "  SHA256：  $shaFile ($sha256)"
Write-Host "  更新清单：$latestJsonFile"
