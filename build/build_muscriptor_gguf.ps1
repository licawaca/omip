param(
    [string]$RepoUrl = "https://github.com/audiohacking/muscriptor.cpp.git",
    [string]$Branch = "main",
    [string]$WorkDir = "",
    [string]$OutBinDir = ""
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
if (-not $WorkDir) {
    $WorkDir = Join-Path $ProjectRoot ".build_muscriptor_cpp"
}
if (-not $OutBinDir) {
    $OutBinDir = Join-Path $ProjectRoot "bin"
}

Write-Host "==> 检査本地编译工具链 (git / cmake / Vulkan SDK)..."
foreach ($tool in @("git", "cmake")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "缺少必需命令：$tool，请先安装或使用 GitHub Actions 云端工作流编译。"
    }
}

$VulkanSdk = $env:VULKAN_SDK
if (-not $VulkanSdk -or -not (Test-Path $VulkanSdk)) {
    Write-Warning "未检测到 VULKAN_SDK 环境变量，将仅编译 CPU SIMD 版本（如需全显卡 Vulkan 加速请安装 LunarG Vulkan SDK）。"
    $VulkanFlag = "OFF"
} else {
    Write-Host "已检测到 Vulkan SDK：$VulkanSdk"
    $VulkanFlag = "ON"
}

if (-not (Test-Path $WorkDir)) {
    Write-Host "==> 克隆 muscriptor.cpp ($Branch)..."
    git clone --depth 1 --recurse-submodules --branch $Branch $RepoUrl $WorkDir
} else {
    Write-Host "==> 更新本地 muscriptor.cpp 源码..."
    Push-Location $WorkDir
    git fetch --depth 1 origin $Branch
    git reset --hard "origin/$Branch"
    git submodule update --init --recursive
    Pop-Location
}

$BuildDir = Join-Path $WorkDir "build-win64"
$GeneratorArgs = @()
if (Get-Command "ninja" -ErrorAction SilentlyContinue) {
    $GeneratorArgs = @("-G", "Ninja")
}

Write-Host "==> 配置 CMake (GGML_VULKAN=$VulkanFlag)..."
cmake -S $WorkDir -B $BuildDir @GeneratorArgs `
    -DCMAKE_BUILD_TYPE=Release `
    -DGGML_VULKAN=$VulkanFlag

Write-Host "==> 编译 Release 产物..."
cmake --build $BuildDir --config Release --parallel

$Exe = Get-ChildItem -Path $BuildDir -Recurse -Include "muscriptor*.exe" |
    Where-Object { $_.Name -match "^muscriptor(-cli)?\.exe$" } |
    Select-Object -First 1

if (-not $Exe) {
    throw "编译未产出 muscriptor.exe，请检查上方 CMake 日志。"
}

New-Item -ItemType Directory -Force -Path $OutBinDir | Out-Null
$TargetExe = Join-Path $OutBinDir "omip-muscriptor-gguf.exe"
Copy-Item -Force $Exe.FullName $TargetExe
Write-Host "==> 编译完成，已部署至：$TargetExe"
