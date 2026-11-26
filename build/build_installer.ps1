# MIDI AI Studio 安装包构建脚本（Inno Setup）
#
# 用法：
#   pwsh -File build\build_installer.ps1
#   pwsh -File build\build_installer.ps1 -UvPath C:\tools\uv.exe
#
# 流程：
#   1) 用系统自带 .NET Framework csc.exe 把 bootstrap\launcher.cs 编译为
#      WinExe「MIDI AI Studio.exe」（嵌入应用图标，无控制台黑框）；
#   2) 拷贝合法文件到暂存目录 build\_installer_stage（严格过滤 __pycache__、
#      模型权重 *.pt/*.pth/*.onnx/*.th、TimGM6mb.sf2、开发日志）；
#   3) 检测 Inno Setup：
#        - 已安装 -> 调用 ISCC.exe 编译出 dist_installer\MIDI_AI_Studio_Setup.exe；
#        - 未安装 -> 保留暂存与启动器，并打印 winget 安装命令。
#
# 仅本地构建，不执行 git push。

param(
    [string]$UvPath = "",
    [switch]$KeepStage
)

$ErrorActionPreference = "Stop"

# ---------------------------------------------------------------- 路径与清理
$scriptDir = $PSScriptRoot
if (-not $scriptDir) { $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path }
$scriptDir = [System.IO.Path]::GetFullPath($scriptDir)
$root = [System.IO.Path]::GetFullPath((Split-Path -Parent $scriptDir))
$stage = [System.IO.Path]::GetFullPath((Join-Path $scriptDir "_installer_stage"))

# 删除前确认目标确为脚本目录下的 _installer_stage，避免误删
if ((Split-Path -Parent $stage) -ne $scriptDir) {
    throw "暂存目录校验失败：$stage"
}

# 清掉可能干扰下载/安装的代理变量
foreach ($name in @("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
                    "NO_PROXY", "no_proxy")) {
    Set-Item -Path "Env:$name" -Value "" -ErrorAction SilentlyContinue
}

$launcherCs = Join-Path $root "bootstrap\launcher.cs"
$icon = Join-Path $root "src\midi_ai\resources\icons\app_icon.ico"
$iss = Join-Path $scriptDir "installer.iss"
$distDir = Join-Path $root "dist_installer"
$setupExe = Join-Path $distDir "omip_Setup.exe"
$launcherOut = Join-Path $stage "omip.exe"

foreach ($required in @($launcherCs, $icon, $iss)) {
    if (-not (Test-Path -LiteralPath $required)) {
        throw "缺少必要文件：$required"
    }
}

Write-Host "=== [1/4] 编译轻量启动器 ===" -ForegroundColor Cyan

# ---------------------------------------------------------------- 查找 csc.exe
$csc = $null
$cscCandidates = @(
    "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe",
    "C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe",
    "C:\Windows\Microsoft.NET\Framework64\v2.0.50727\csc.exe",
    "C:\Windows\Microsoft.NET\Framework\v2.0.50727\csc.exe"
)
$onPath = Get-Command csc.exe -ErrorAction SilentlyContinue
if ($onPath) { $cscCandidates = @($onPath.Source) + $cscCandidates }
foreach ($candidate in $cscCandidates) {
    if ($candidate -and (Test-Path -LiteralPath $candidate)) { $csc = $candidate; break }
}
if (-not $csc) { throw "找不到 csc.exe，请先安装 .NET Framework（系统通常自带）。" }

# ---------------------------------------------------------------- 准备暂存目录
if (Test-Path -LiteralPath $stage) {
    Remove-Item -LiteralPath $stage -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $stage | Out-Null

$previousEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    # csc 需要引号包裹含空格的路径
    $cscArgs = @("/nologo", "/target:winexe", "/platform:anycpu", "/optimize+",
                 ('"/out:' + $launcherOut + '"'), ('/win32icon:"' + $icon + '"'),
                 ('"' + $launcherCs + '"'))
    & $csc @cscArgs
    if ($LASTEXITCODE -ne 0) { throw "csc.exe 编译失败（exit $LASTEXITCODE）" }
} finally {
    $ErrorActionPreference = $previousEap
}
if (-not (Test-Path -LiteralPath $launcherOut)) {
    throw "启动器未生成：$launcherOut"
}
$launcherSize = (Get-Item -LiteralPath $launcherOut).Length
Write-Host ("  [OK] {0}  ({1:N1} KB)" -f (Split-Path -Leaf $launcherOut), ($launcherSize / 1KB)) -ForegroundColor Green

Write-Host ""
Write-Host "=== [2/4] 拷贝随包文件到暂存目录 ===" -ForegroundColor Cyan

# 独立 uv.exe：优先仓库 bin\uv.exe，其次 PATH 中的 uv，再次 -UvPath
$uvSrc = $null
$uvCandidates = @()
if ($UvPath) { $uvCandidates += $UvPath }
$uvCandidates += (Join-Path $root "bin\uv.exe")
$uvOnPath = Get-Command uv -ErrorAction SilentlyContinue
if ($uvOnPath) { $uvCandidates += $uvOnPath.Source }
foreach ($candidate in $uvCandidates) {
    if ($candidate -and (Test-Path -LiteralPath $candidate -PathType Leaf)) { $uvSrc = $candidate; break }
}
if ($uvSrc) {
    New-Item -ItemType Directory -Force -Path (Join-Path $stage "bin") | Out-Null
    Copy-Item -LiteralPath $uvSrc -Destination (Join-Path $stage "bin\uv.exe") -Force
    Write-Host "  [OK]   bin\uv.exe  <- $uvSrc" -ForegroundColor Green
} else {
    Write-Host "  [警告] 未找到 uv.exe；随包不包含内置 uv。安装脚本会回退使用系统 PATH 中的 uv。" -ForegroundColor Yellow
}

# 根目录文件（普通用户安装目录不附带开发者向 README.md，随包附带 LICENSE 与第三方许可清单）
foreach ($rel in @("main.py", "LICENSE", "THIRD_PARTY_LICENSES.md")) {
    $src = Join-Path $root $rel
    if (Test-Path -LiteralPath $src -PathType Leaf) {
        Copy-Item -LiteralPath $src -Destination (Join-Path $stage $rel) -Force
        Write-Host "  [OK]   $rel" -ForegroundColor Green
    } elseif ($rel -eq "THIRD_PARTY_LICENSES.md") {
        Write-Host "  [警告] 缺少 $rel，安装包将不含第三方许可清单。" -ForegroundColor Yellow
    } else {
        throw "缺少必要文件：$src"
    }
}

# bootstrap\（自检/安装脚本）；launcher.cs 仅用于编译启动器，
# 安装包内只随附已编译的 MIDI AI Studio.exe，不附带 C# 源码。
New-Item -ItemType Directory -Force -Path (Join-Path $stage "bootstrap") | Out-Null
foreach ($rel in @("check_env.py", "setup.ps1")) {
    $src = Join-Path $root "bootstrap\$rel"
    if (-not (Test-Path -LiteralPath $src -PathType Leaf)) { throw "缺少 bootstrap\$rel" }
    Copy-Item -LiteralPath $src -Destination (Join-Path $stage "bootstrap\$rel") -Force
    Write-Host "  [OK]   bootstrap\$rel" -ForegroundColor Green
}

# src\（源码与资源，robocopy 过滤）
$ErrorActionPreference = "Continue"
$roboArgs = @((Join-Path $root "src"), (Join-Path $stage "src"),
              "/E", "/XD", "__pycache__",
              "/XF", "*.pyc", "*.pyo", "*.pt", "*.pth", "*.onnx", "*.th",
              "*.ckpt", "*.safetensors", "TimGM6mb.sf2", "*.log",
              "*.wav", "*.mid", "*.midi",
              "/NFL", "/NDL", "/NJH", "/NJS", "/NP")
& robocopy @roboArgs | Out-Null
$roboExit = $LASTEXITCODE
$ErrorActionPreference = $previousEap
if ($roboExit -ge 8) { throw "robocopy src 失败（exit $roboExit）" }
$srcCount = (Get-ChildItem -LiteralPath (Join-Path $stage "src") -Recurse -File -ErrorAction SilentlyContinue).Count
Write-Host "  [OK]   src\（$srcCount 个文件）" -ForegroundColor Green

# ---------------------------------------------------------------- 内容校验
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
    "bin\uv.exe",
    "src\midi_ai\resources\icons\app_icon.ico",
    "src\midi_ai\resources\icons\app_icon.png",
    "src\midi_ai\resources\fonts\MuseScore_General.sf3",
    "src\midi_ai\resources\licenses\MuseScore_General_License.md"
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

# 禁止出现的条目（用 Where-Object 过滤，避免 -LiteralPath 下 -Include 失效）
$forbidden = @()
$forbidden += Get-ChildItem -LiteralPath $stage -Recurse -File -ErrorAction SilentlyContinue |
    Where-Object { $_.Extension -in ".pt", ".pth", ".onnx", ".th", ".ckpt", ".safetensors" }
$forbidden += Get-ChildItem -LiteralPath $stage -Recurse -Directory -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -eq "__pycache__" -or $_.Name -eq ".venv" }
$forbidden += Get-ChildItem -LiteralPath $stage -Recurse -File -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -eq "TimGM6mb.sf2" }
foreach ($item in $forbidden) {
    $relName = $item.FullName.Substring($stage.Length + 1)
    Write-Host "  [不应存在] $relName" -ForegroundColor Red
    $errors.Add("存在违禁文件：$relName")
}

$totalSize = (Get-ChildItem -LiteralPath $stage -Recurse -File -ErrorAction SilentlyContinue |
              Measure-Object -Property Length -Sum).Sum
Write-Host ("  暂存合计：{0:N1} MB" -f ($totalSize / 1MB))

if ($errors.Count -gt 0) {
    throw ("暂存内容校验失败：`n  " + ($errors -join "`n  "))
}
Write-Host "  [OK]   必需文件齐全，违禁文件已排除" -ForegroundColor Green

# ---------------------------------------------------------------- 编译安装包
Write-Host ""
Write-Host "=== [4/4] 编译安装包 ===" -ForegroundColor Cyan

$iscc = $null
$isccCandidates = @(
    "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
    "C:\Program Files\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 5\ISCC.exe",
    "C:\Program Files (x86)\Inno Setup 5\ISCC.exe",
    "C:\Program Files\Inno Setup 5\ISCC.exe"
)
$isccOnPath = Get-Command ISCC.exe -ErrorAction SilentlyContinue
if ($isccOnPath) { $isccCandidates = @($isccOnPath.Source) + $isccCandidates }
foreach ($candidate in $isccCandidates) {
    if ($candidate -and (Test-Path -LiteralPath $candidate -PathType Leaf)) { $iscc = $candidate; break }
}

if (-not $iscc) {
    Write-Host "  [跳过] 未检测到 Inno Setup（ISCC.exe），本次只完成暂存与启动器编译。" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "  暂存目录（已校验）：$stage" -ForegroundColor Green
    Write-Host "  启动器：            $launcherOut" -ForegroundColor Green
    Write-Host ""
    Write-Host "  安装 Inno Setup 后重新运行本脚本即可生成最终安装包：" -ForegroundColor Cyan
    Write-Host "    winget install JRSoftware.InnoSetup" -ForegroundColor White
    Write-Host ""
    Write-Host "  最终产物：$setupExe"
    exit 0
}

# installer.iss 必须以 UTF-8 with BOM 编译，否则中文字面量乱码
$issBytes = [System.IO.File]::ReadAllBytes($iss)
if (-not ($issBytes.Length -ge 3 -and $issBytes[0] -eq 0xEF -and $issBytes[1] -eq 0xBB -and $issBytes[2] -eq 0xBF)) {
    $bom = [byte[]](0xEF, 0xBB, 0xBF)
    [System.IO.File]::WriteAllBytes($iss, $bom + $issBytes)
    Write-Host "  [OK]   已为 installer.iss 补齐 UTF-8 BOM" -ForegroundColor Green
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
$setupSize = (Get-Item -LiteralPath $setupExe).Length
Write-Host ""
Write-Host "=== 完成 ===" -ForegroundColor Green
Write-Host "  安装包：$setupExe"
Write-Host ("  体积：  {0:N1} MB" -f ($setupSize / 1MB))
Write-Host "  内容校验：必需文件齐全；已排除 __pycache__、模型权重、TimGM6mb.sf2、开发日志。"
Write-Host ""
Write-Host "  按 README 的验收清单在干净环境试装一次：双击安装包 -> 下一步 -> 选目录 -> 观察显卡档位预选 -> 完成后检查桌面/开始菜单快捷方式与 .venv。"

if (-not $KeepStage) {
    Write-Host ""
    Write-Host "  （保留暂存目录供检查：$stage）" -ForegroundColor DarkGray
}
