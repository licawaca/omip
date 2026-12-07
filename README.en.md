<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="src/midi_ai/resources/icons/omip_wordmark_dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="src/midi_ai/resources/icons/omip_wordmark_light.svg" />
  <img src="src/midi_ai/resources/icons/omip_wordmark_light.svg" width="210" alt="omip" />
</picture>

# omip

Local Windows Desktop Studio for Audio-to-MIDI, Stem Separation, and Piano Transcription

[简体中文](README.md) | **English** | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md) | [Русский](README.ru.md)

[![Windows](https://img.shields.io/badge/Platform-Windows%2010%2F11%20(64--bit)-0078D6?style=flat-square)](https://github.com/licawaca/omip/releases/latest)
[![UI](https://img.shields.io/badge/UI-Tauri%202%20%2B%20React%2019-24C8DB?style=flat-square)](https://v2.tauri.app/)
[![Backend](https://img.shields.io/badge/Backend-FastAPI%20%2B%20PyTorch-3776AB?style=flat-square)](https://www.python.org/)
[![Languages](https://img.shields.io/badge/Languages-5%20Locales-10B981?style=flat-square)](README.md)
[![Release](https://img.shields.io/github/v/release/licawaca/omip?style=flat-square&label=Release&color=blue)](https://github.com/licawaca/omip/releases/latest)
[![License](https://img.shields.io/badge/License-Non--Commercial-orange?style=flat-square)](LICENSE)

[Download Installer (v1.1.2)](https://github.com/licawaca/omip/releases/download/v1.1.2/omip_Setup.exe) · [Releases](https://github.com/licawaca/omip/releases/latest) · [What's New in v1.1.2](#whats-new-in-v112) · [Installation](#installation) · [Models](#models) · [FAQ](#faq) · [Developer Guide](#developer-guide) · [License](#license)

</div>

---

**omip** is a local Windows 10 / 11 (64-bit) desktop workstation for Audio-to-MIDI conversion, stem separation, and piano sheet transcription. It turns MP3 / WAV / FLAC / M4A / OGG tracks into clean standard MIDI and MusicXML scores as well as isolated audio stems: import audio -> ~1s AI acoustic diagnosis & preset recommendation -> direct transcription or two-stage separation -> multi-model consensus & smart region re-transcription -> synchronized sheet score / piano roll preview (with full CC64 sustain pedal) -> export MIDI / MusicXML / stems.

> This repository includes source code, vector assets, and the built-in SoundFont only. **Model weights, PyTorch / CUDA runtimes, and FFmpeg are not bundled.**  
> The installer provisions dependencies matched to your GPU automatically, and weights can be downloaded on demand from the in-app **Models** hub for offline use.

---

## What's New in v1.1.2

- **Update check no longer dies on GitHub rate limits**: when the anonymous `api.github.com` quota is exhausted (HTTP 403), omip resolves the latest tag through the `releases/latest` redirect and pulls `latest.json` straight from the release assets, keeping the proxy mirror as a further fallback - it only reports an error when all three paths fail.
- **A trustworthy verdict even offline**: the last signature-verified manifest is cached for 7 days, so a fully offline machine falls back to it and the UI labels the result as an offline manifest instead of flashing a bare `Failed to fetch`.
- **Readable failure reasons**: `UpdaterError` is mapped to HTTP 503 with an actionable detail (for example "HTTP 403 (GitHub API anonymous quota exhausted / rate limited)"), uncaught-exception 500 responses now carry CORS headers, and the frontend reads the body once and no longer collapses network-layer errors into `Failed to fetch`.
- **Regression tests**: `tests/test_v1_updater.py` now covers quota-exhausted fallback, cache fallback, cache expiry rejection and the diagnostic wording.

## v1.1.1 Feature Highlights

- **Piano-Roll Zoom Slider & Color Legend**:
  - A new **horizontal zoom slider** in the roll toolbar zooms continuously from 1x to the maximum around the playhead (or viewport centre), while the existing Ctrl+wheel deep zoom still works;
  - A new **Legend** button (hover or click) explains every roll color at a glance — blue verified notes, amber outline for low-consensus notes, bright yellow for region-repair additions, red dashed boxes for suspected missed notes, and red-outlined likely ghosts — plus richer hover tooltips (pitch, time range, track name and track colour).
- **Unified Track Colour with Legacy Normalization**: The default track colour moves from grey `#8e8e98` to brand blue `#5b9dff`; when older projects and sessions load, legacy grey track colours are ignored so the roll no longer turns into a grey slab.
- **Hand-Render Mode Reset Fix**: Re-rendering, local re-transcription and session restore now force `both`, fixing the case where a previous right-hand/left-hand-only render left new notes playing (or missing) on one hand only.
- **AI Audio Advisor schema v5 (accompaniment mixes no longer pass as solo piano)**:
  - Representative sampling changes from 3 × 8 s to **5 × 5 s windows (15% / 35% / 55% / 72% / 88%)**, so short intro/outro solo passages can no longer hide an accompaniment in the middle;
  - Adds **deep_sub_ratio (<80 Hz)**, **floor_ratio (P15/P90 level floor)** and **spectral_flatness_p90**; "clean solo piano" now requires every cue (percussiveness, sub-bass, reverb tail, spectral flatness) to agree, so piano tracks with bass beds or string pads route through two-stage separation instead of direct transcription.
- **Ensemble Ultra 4-Model Ghost Cleanup**: Weak 2/4 ties that lack the `transkun` + `bytedance_hr` physical-onset pair now pass a relative-energy plus local harmonic-SNR review, and weak octave ghosts sitting one octave above a ≥3-vote fundamental are dropped; single-model candidates in Ultra require velocity ≥ 34 with a raised threshold for weak priors.
- **Finer GGUF Model-Card State**: When GGUF weights are downloaded but `omip-muscriptor-gguf.exe` is missing, the card shows a "Weights OK · No Binary" warning badge plus an inline hint (NVIDIA users can run the PyTorch MuScriptor Large / Medium build without compiling the Vulkan binary).
- **Cleaner Preset Picker**: The 6 workflow presets now use the same colour dots as the model legend, and only show an `n/m` counter while dependencies are still missing.

Regression coverage added for stale `hand_render_mode="right"` session restore, legacy `#8e8e98` track colours, 4-model weak single-vote ghosts, and accompaniment mixes staying out of `solo_piano`; `tools/check_i18n.py` reports 5 locales × 750 keys with 100% placeholder parity.

## v1.1.0 Feature Highlights

- **Full-Stack 5-Language Localization (Simplified Chinese / English / Traditional Chinese / Japanese / Russian)**:
  - Complete localization across the React web UI (735 keys), Windows Inno Setup wizard (auto-selects OS UI language with manual switcher), `setup.ps1` bootstrap output, and Tauri system tray & native dialogs;
  - Fresh interactive installs automatically seed the chosen installer language into the initial app settings; Simplified Chinese defaults to China mirrors while the other 4 languages default to official upstream mirrors.
- **Multi-Vendor GPU Detection & Automatic CPU Fallback**:
  - Automatically matches **NVIDIA CUDA** (`cu128` for RTX 50 Blackwell, `cu124` for GTX 10/16 & RTX 20–40), **AMD ROCm (Experimental Beta)** (RX 7000 / 9000 / Radeon 880M / 890M / AI Max on Windows 11), and **Intel XPU (Experimental Beta)** (Arc discrete & Core Ultra iGPU);
  - Enforces a **Windows 11 build check** (AMD GPUs on Windows 10 safely default to `cpu`) and **install-time CPU fallback** (if experimental `rocm` or `xpu` setup fails, `setup.ps1` cleanly reinstalls CPU PyTorch instead of aborting). At runtime, `gpu.py` executes real matmul, `rfft`, and `stft` probes and falls back silently to CPU if a driver issue occurs.
- **Next-Gen Two-Stage Separation, De-Reverb & 1.4B Transcription**:
  - **Two-Stage Ultra-Clean 6-Stem Separation**: Adds **BS-RoFormer HyperACE v2** (everyday default), **BS-RoFormer Resurrection** (dense vocal/pop mixes), **BS-RoFormer Revive 2** (ultra-low vocal bleed), and **ViperX 2-Stage 6-Stem**, plus an independent **Mel-Band RoFormer De-Reverb** pre-processing toggle;
  - **Expanded Transcription Engines**: Adds **Ensemble Ultra** (4-model consensus) and **MuScriptor Large (1.4B)** (pure streaming BF16 loader using ~3.5 GB peak VRAM so it runs on 8 GB GPUs without `mmap` crashes), updates **Ensemble Pro** (Aria-led orchestral/multi-instrument branch), and integrates **Beat This** (beats/downbeats/time signature), **BTC-ISMIR19** (170-chord vocabulary), **RMVPE**, and **ADTOF**;
  - **6 One-Click Workflow Presets + AI Audio Advisor + Calibrated ETA**: Runs a ~1-second acoustic check on import and offers hardware-matched and max-accuracy one-click presets with calibrated runtime estimates.
- **Synchronized Sheet Score & Smart Region Repair**:
  - **One-Click Nearest Red-Zone Select & Local Re-Transcription**: Automatically jumps to the nearest low-confidence region relative to the playhead (without jarring zoom jumps) and suggests suitable models for re-transcribing that slice; repaired regions display a **pale-yellow timeline marker** with click-to-undo, `Ctrl+Y` redo, and hover highlight for newly added notes (with an always-highlight setting toggle);
  - **Synchronized Sheet Score & Compact Single-Row Toolbar**: Live-scrolling 5-line notation synced with playback, **MusicXML export**, 61-key game adaptation, full **CC64 sustain pedal** pipeline, 2x-oversampled SoundFont preview, and smart Spacebar playback toggle.
- **Lean Tauri 2 Architecture & Signed Silent In-App Updates**:
  - Retires legacy PySide6/Qt GUI completely, running **Tauri 2 (Rust) + React 19 + isolated Python 3.12 FastAPI backend** managed via Windows Job Objects for guaranteed VRAM cleanup;
  - Built-in updater verifies **Ed25519 signature + SHA256 + PE headers** and runs silent lossless upgrades that preserve 100% of `.venv`, downloaded weights, settings, and project data.

---

## Installation

### Setup Steps

1. Download **`omip_Setup.exe`** (`v1.1.2`, ~32.1 MB) from [Releases](https://github.com/licawaca/omip/releases/latest).
2. Run the installer and pick your preferred language (**简体中文 / English / 繁體中文 / 日本語 / Русский**):
   - Default install path is `%LOCALAPPDATA%\Programs\omip` (no admin rights required). Existing installations are detected via registry for lossless in-place upgrades.
   - The wizard inspects your GPU and Windows version to pre-select a PyTorch profile (editable):

     | Hardware & OS | Pre-selected Profile | Notes |
     | --- | --- | --- |
     | NVIDIA RTX 50 Series (Blackwell) | `cu128` | PyTorch CUDA 12.8 |
     | NVIDIA GTX 10/16, RTX 20–40 Series | `cu124` | PyTorch CUDA 12.4 |
     | AMD RX 7000 / 9000, Radeon 880M/890M, AI Max (Windows 11 only) | `rocm` (**Experimental Beta**) | Falls back to CPU if setup fails |
     | Intel Arc discrete / Core Ultra iGPU | `xpu` (**Experimental Beta**) | Falls back to CPU if setup fails |
     | Legacy AMD/Intel GPUs, Win10 AMD, or no dGPU | `cpu` | Runs out-of-the-box with built-in Transkun 2.0 |

3. Click **Install**. Bundled `uv.exe` creates an isolated Python 3.12 `.venv`, installs matched packages with resumable downloads, and validates everything via `bootstrap\check_env.py`.
4. Shortcuts for **omip** and **Switch GPU or Repair Environment** are added to the Start Menu.

---

## Models

Open **Models** in the top bar to download weights on demand (custom model directory supported; works completely offline once downloaded).

### Piano & Multi-Instrument Transcription

| Model | Tier / Min VRAM | Size | License | Notes |
| --- | --- | --- | --- | --- |
| **Ensemble Ultra** | S · 6G+ | Reuses members | Ensemble | 4-model consensus fusion balancing polyphonic detail and accuracy |
| **Ensemble Pro** | S · 4G+ | Reuses members | Ensemble | Serial fusion of Transkun + Aria-AMT + ByteDance (incl. Aria-led multi-instrument mode) |
| **MuScriptor Large (1.4B)** | S · 8G (~3.5G peak) | ~5.6 GB | CC BY-NC 4.0 (HF Token) | 48-layer flagship multi-instrument model with streaming BF16 loader |
| **MuScriptor Medium (307M)** | S · 6G+ | ~1.2 GB | CC BY-NC 4.0 (HF Token) | Conditional piano/multi-instrument model with 4-step HF Token wizard (DPAPI encrypted) |
| **Aria-AMT** | A+ · 4G+ | ~426 MB | Apache-2.0 | Dual-threshold soft-note protection & dynamic cursor anti-truncation |
| **Transkun 2.0** | A · CPU | ~54 MB | MIT | Bundled in package; instant setup with native float32 input and fast CPU speed |
| **ByteDance High-Res** | B · 4G+ | ~165 MB | CC BY 4.0 (code MIT) | Pure PyTorch CRNN high-resolution piano & pedal transcription |
| **MuScriptor GGUF (Small/Med/Large)** | B / A+ / S · CPU–6G | ~200 MB–2.6 GB | CC BY-NC 4.0 | Optional GGUF+Vulkan quantized weights via sidecar bridge |

### Separation, De-Reverb & Auxiliary Analysis

| Model | Category / Tier | Min VRAM | Notes |
| --- | --- | --- | --- |
| **BS-RoFormer HyperACE v2** | Separation · S | 6G+ | Everyday default for clean 2-stage 6-stem vocal removal & accompaniment |
| **BS-RoFormer Resurrection** | Separation · S | 6G+ | Heavy-mix alternative preserving sharp piano note attacks |
| **BS-RoFormer Revive 2** | Separation · S | 6G+ | Ultra-low vocal bleed specialist |
| **BS-RoFormer 6-Stem / ViperX 2-Stage** | Separation · S | 6G+ | Splits piano, guitar, vocals, drums, bass, and other stems |
| **BS-RoFormer 4-Stem** | Separation · A+ | 6G+ | High-precision MUSDB18 4-stem separation |
| **Mel-Band RoFormer De-Reverb** | Pre-process · S | 6G+ | Optional toggle (`anvuew` 18.81 dB) to dry out hall/live reverb |
| **Demucs `htdemucs_ft` / `htdemucs`** | Separation · B / C | 6G+ / 4G / CPU | Classic 4-stem and lightweight CPU-friendly fallback |
| **Beat This / BTC-ISMIR19 / RMVPE / ADTOF** | Analysis · A / A+ | CPU / Any | Deep beat/downbeat tracking, 170-chord recognition, vocal F0, drum transcription |

---

## FFmpeg (Recommended)

FFmpeg is **not bundled** due to licensing. To decode MP3 / FLAC / M4A / OPUS formats, install an LGPL build on your `PATH`:

```powershell
winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
```

---

## FAQ

**1. Why is the installer only ~32.1 MB while first-time setup downloads several GB?**  
PyTorch builds differ by GPU (`cu128`, `cu124`, `rocm`, `xpu`, `cpu`). The installer keeps only code, the Tauri host, the SoundFont, and `uv.exe`, fetching GPU-matched wheels once during initial setup. Upgrades preserve `.venv` and skip re-downloading.

**2. What if experimental AMD ROCm or Intel XPU fails on my machine?**  
Both `rocm` and `xpu` are currently **Experimental Beta**. If installation fails, `setup.ps1` automatically falls back to CPU PyTorch. At any time you can open **Switch GPU or Repair Environment** in the Start Menu `omip` folder and switch to `cpu`.

**3. How do updates and model storage work?**  
Click **Settings & Updates -> Check for Updates** inside the app for Ed25519 + SHA256 verified silent upgrades. All downloaded weights live in your configured model directory and can be removed from the **Models** page.

---

## Developer Guide

```powershell
# 1. Python backend environment
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe bootstrap\check_env.py

# 2. Frontend build (React 19 + TypeScript + Vite)
npm --prefix frontend install
npm --prefix frontend run typecheck
npm --prefix frontend run build

# 3. i18n parity & Rust / Python test suites
.venv\Scripts\python.exe tools\check_i18n.py
cargo test --manifest-path src-tauri\Cargo.toml
.venv\Scripts\python.exe tools\run_all_tests.py

# 4. Build 5-language Windows installer & signed latest.json
powershell -ExecutionPolicy Bypass -File build\build_installer.ps1
```

---

## Directory Structure

```text
main.py                    Python AI backend entry point (--server / self-test)
bootstrap/                 Environment validator & multilingual setup (check_env.py / setup.ps1)
build/                     Inno Setup 5-language packaging scripts (build_installer.ps1 / installer.iss)
frontend/                  Tauri 2 web studio (React 19 + TypeScript + 5-locale i18n)
src-tauri/                 Tauri 2 Rust host (Win32 Job Object / localized tray & dialogs / updater)
src/midi_ai/               Core AI engines, FastAPI server, audio advisor, ETA, updater, DPAPI config
tools/                     Layered test runner (run_all_tests.py) & i18n parity check (check_i18n.py)
tests/                     Core, server, GPU/installer, and E2E regression test suites
```

---

## License

- Application source code & installer: **omip Non-Commercial License (non-commercial use only; resale/commercial sale prohibited)** — see [LICENSE](LICENSE).
- Built-in SoundFont `MuseScore_General.sf3`: `src/midi_ai/resources/licenses/MuseScore_General_License.md`.
- Aria-AMT inference adaptation notice (Apache-2.0): `src/midi_ai/resources/licenses/Aria_AMT_Apache2_Notice.md`.
- Full third-party dependencies & model weight licenses: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
