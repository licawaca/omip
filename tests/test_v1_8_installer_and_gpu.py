"""v1.8 安装包 5 语言完整性、环境依赖对齐与显卡匹配/降级逻辑回归测试。"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bootstrap"))

import check_env  # noqa: E402

EXPECTED_ISS_LANGS = (
    "chinesesimplified",
    "english",
    "chinesetraditional",
    "japanese",
    "russian",
)


def test_installer_5_languages_and_guards() -> None:
    iss_path = ROOT / "build" / "installer.iss"
    tw_isl_path = ROOT / "build" / "languages" / "ChineseTraditional.isl"

    assert tw_isl_path.is_file(), "缺少 build/languages/ChineseTraditional.isl"
    tw_raw = tw_isl_path.read_bytes()
    assert tw_raw.startswith(b"\xef\xbb\xbf"), "ChineseTraditional.isl 必须带 UTF-8 BOM"
    tw_text = tw_raw.decode("utf-8-sig")
    assert "LanguageName=繁體中文" in tw_text
    assert "LanguageID=$0404" in tw_text
    assert "LanguageCodePage=950" in tw_text

    iss_raw = iss_path.read_bytes()
    assert iss_raw.startswith(b"\xef\xbb\xbf"), "installer.iss 必须带 UTF-8 BOM"
    iss_text = iss_raw.decode("utf-8-sig")

    assert "ShowLanguageDialog=yes" in iss_text
    assert "LanguageDetectionMethod=uilanguage" in iss_text
    for lang in EXPECTED_ISS_LANGS:
        assert re.search(rf'^\s*Name:\s*"{lang}"\s*;', iss_text, re.MULTILINE), f"缺少语言声明: {lang}"

    # 校验每个 CustomMessage 键在 5 种语言下 100% 对齐
    cm_section = iss_text.split("[CustomMessages]", 1)[1].split("\n[", 1)[0]
    by_lang: dict[str, set[str]] = {lang: set() for lang in EXPECTED_ISS_LANGS}
    for line in cm_section.splitlines():
        s = line.strip()
        if not s or s.startswith(";"):
            continue
        m = re.match(r"^([a-z]+)\.([A-Za-z0-9_]+)\s*=", s)
        if m and m.group(1) in by_lang:
            by_lang[m.group(1)].add(m.group(2))

    base_keys = by_lang["chinesesimplified"]
    assert len(base_keys) >= 25, f"CustomMessages 条目过少: {len(base_keys)}"
    for lang in EXPECTED_ISS_LANGS:
        missing = base_keys - by_lang[lang]
        extra = by_lang[lang] - base_keys
        assert not missing, f"{lang} 缺少 CustomMessages 键: {sorted(missing)}"
        assert not extra, f"{lang} 多出未对齐 CustomMessages 键: {sorted(extra)}"

    # 验证脚本内所有 {cm:Key} 与 CustomMessage('Key') 均有定义
    refs = set(re.findall(r"\{cm:([A-Za-z0-9_]+)\}", iss_text))
    refs |= set(re.findall(r"CustomMessage\('([A-Za-z0-9_]+)'\)", iss_text))
    undefined = refs - base_keys
    assert not undefined, f"存在未定义的 CustomMessage 引用: {sorted(undefined)}"

    # Win11 Build >= 22000 判定与首次安装语言保护锁
    assert "IsWindows11OrLater" in iss_text and "22000" in iss_text
    assert "(not WizardSilent) and (not IsSilentUpdate) and (not IsUpgradeInstall)" in iss_text
    assert "not FileExists(SettingsPath)" in iss_text


def test_check_env_and_setup_ps1_alignment() -> None:
    setup_path = ROOT / "bootstrap" / "setup.ps1"
    setup_text = setup_path.read_text(encoding="utf-8")

    assert "pillow" not in check_env.REQUIRED, "check_env.REQUIRED 不应再包含已废弃的 pillow"
    for pkg in check_env.REQUIRED:
        if pkg in ("torch", "torchaudio"):
            continue
        assert re.search(rf"['\"]{re.escape(pkg)}['\"]", setup_text), (
            f"check_env.REQUIRED 中的 {pkg} 未出现在 setup.ps1 安装列表中"
        )

    assert "Install-TorchStack 'cpu' -ForceReinstall" in setup_text, "缺少 ROCm/XPU 失败自动降级 CPU 保底逻辑"
    assert "gpu_fallback_cpu" in setup_text
    assert "rocm_win10" in setup_text


def test_setup_ps1_syntax_and_gpu_profile_resolution() -> None:
    setup_path = ROOT / "bootstrap" / "setup.ps1"
    ps_script = f"""
$errors = $null
$tokens = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile('{str(setup_path).replace("'", "''")}', [ref]$tokens, [ref]$errors)
if ($errors -and $errors.Count -gt 0) {{
    $errors | ForEach-Object {{ Write-Error $_.Message }}
    exit 1
}}

# 抽取并测试 Resolve-GpuProfile（依赖最小桩函数与变量）
function Write-Info {{ param([string]$Message) }}
function Write-Warn2 {{ param([string]$Message) }}
function Get-Msg {{ param([string]$Key, [object[]]$FmtArgs = @()) return $Key }}

$funcAst = $ast.FindAll({{ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Resolve-GpuProfile' }}, $true)[0]
Invoke-Expression $funcAst.Extent.Text

$osBuild = [int][System.Environment]::OSVersion.Version.Build
$expectedRocm = if ($osBuild -ge 22000) {{ 'rocm' }} else {{ 'cpu' }}

$cases = @(
    @('cu128', @('NVIDIA GeForce RTX 5070 Laptop GPU')),
    @('cu124', @('GameViewer Virtual Display Adapter', 'NVIDIA GeForce RTX 4060')),
    @('cu124', @('NVIDIA GeForce GTX 1060 6GB')),
    @($expectedRocm, @('AMD Radeon RX 7900 XTX')),
    @($expectedRocm, @('AMD Radeon RX 9070 XT')),
    @('cpu', @('AMD Radeon RX 6700 XT')),
    @('xpu', @('Intel(R) Arc(TM) A770 Graphics')),
    @('xpu', @('Intel(R) Graphics')),
    @('cpu', @('Intel(R) UHD Graphics 770')),
    @('cpu', @('Microsoft Basic Display Adapter'))
)
foreach ($c in $cases) {{
    $want = $c[0]
    $got = Resolve-GpuProfile $c[1]
    if ($got -ne $want) {{
        Write-Error ("GPU match mismatch for " + ($c[1] -join ', ') + ": want=$want got=$got")
        exit 2
    }}
}}
Write-Output "PS_OK"
"""
    proc = subprocess.run(
        ["powershell.exe", "-NoLogo", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    assert proc.returncode == 0 and "PS_OK" in proc.stdout, (
        f"setup.ps1 语法或显卡匹配测试失败 rc={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def main() -> int:
    test_installer_5_languages_and_guards()
    print("[PASS] v1.8 installer.iss 5 语言键对齐、BOM、Win11 判定与设置保护通过")
    test_check_env_and_setup_ps1_alignment()
    print("[PASS] v1.8 check_env 与 setup.ps1 依赖对齐及 A/I 卡降级兜底逻辑通过")
    test_setup_ps1_syntax_and_gpu_profile_resolution()
    print("[PASS] v1.8 setup.ps1 PS5.1 语法解析与多品牌显卡匹配矩阵通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
