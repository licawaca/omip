<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="src/midi_ai/resources/icons/omip_wordmark_dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="src/midi_ai/resources/icons/omip_wordmark_light.svg" />
  <img src="src/midi_ai/resources/icons/omip_wordmark_light.svg" width="210" alt="omip" />
</picture>

# omip

Windows 桌面端音频转 MIDI、音源分离与钢琴扒谱工作室 (Audio to MIDI / Piano Transcription & Stem Separation)

[![Windows](https://img.shields.io/badge/Platform-Windows%2010%2F11%20(64--bit)-0078D6?style=flat-square)](https://github.com/licawaca/omip/releases/latest)
[![UI](https://img.shields.io/badge/UI-Tauri%202%20%2B%20React%2019-24C8DB?style=flat-square)](https://v2.tauri.app/)
[![Backend](https://img.shields.io/badge/Backend-FastAPI%20%2B%20PyTorch-3776AB?style=flat-square)](https://www.python.org/)
[![Release](https://img.shields.io/github/v/release/licawaca/omip?style=flat-square&label=Release&color=blue)](https://github.com/licawaca/omip/releases/latest)
[![License](https://img.shields.io/badge/License-Non--Commercial-orange?style=flat-square)](LICENSE)

[下载安装包 (v1.0.1)](https://github.com/licawaca/omip/releases/download/v1.0.1/omip_Setup.exe) · [Releases](https://github.com/licawaca/omip/releases/latest) · [安装与使用](#安装与使用) · [模型与下载](#模型与下载) · [常见问题](#常见问题) · [开发者指南](#开发者指南) · [许可证](#许可证)

</div>

---

omip 是一个运行于 Windows 10 / 11（64 位）本地的音频转 MIDI 与音源分离桌面工作室，支持将 MP3 / WAV / FLAC / M4A / OGG 等常见音频高质量转写为标准 MIDI，并拆分为独立分轨音频：导入音频 -> 按需直转或音源分离 -> 钢琴/多乐器转写 -> 钢琴卷帘预览（含 CC64 延音踏板）与分轨波形试听 -> 混音导出标准 MIDI / 多格式分轨。

`v1.0.0` 已升级为 **Tauri 2（Rust）+ React 19 / TypeScript + 独立 Python FastAPI AI 后端** 架构：UI 渲染与 PyTorch 推理进程彻底隔离，配备 **BS-RoFormer 6 轨/4 轨旗舰分离**与 **Ensemble Pro 三模型共识融合 / MuScriptor Medium / Aria-AMT / Transkun 2.0 / ByteDance High-Res** 转写矩阵；无独显或老驱动环境自动无感回退至 CPU，使用内置 **Transkun 2.0** 即可运行。

`v1.0.1` 修复 Ensemble Pro 在管弦乐 / 多乐器素材上的漏音：当 Aria-AMT 音符规模显著高于 Transkun 与 ByteDance（>= 400 个且 >= 其他模型中位数的 1.6 倍）时自动启用 Aria 主导融合，放宽 Aria 独有音符准入；实测同曲频谱覆盖率 45% -> 52%，准确率基本不变，钢琴独奏曲行为不变。

> 仓库仅包含源码、图标矢量图与内置软波表音色库，**不包含模型权重、PyTorch / CUDA 运行库和 FFmpeg**。  
> 安装向导会按本机显卡档位自动配置匹配依赖；模型权重可在软件「模型中心」按需下载后离线运行。

## 主要特性

- **多引擎转写矩阵与分级标识**：
  - **Ensemble Pro**（S 旗舰 · 默认推荐）：单模型串行融合 Transkun 2.0 + Aria-AMT + ByteDance High-Res（峰值显存 <= 3.5 GB），内置声学局域弱音保护、泛音鬼影抑制与 CC64 踏板多数决融合；已就绪至少 2 个成员即可运行。
  - **MuScriptor Medium**（S 旗舰 · 约 1.2 GB）：支持条件钢琴及多乐器转写，软件内提供 4 步图文向导与 DPAPI 加密 Token 管理。
  - **Aria-AMT**（A+ 次旗舰）：双阈值弱音保护与动态游标防截断，适应真实录音、大混响与强弱大幅度动态钢琴曲。
  - **Transkun 2.0**（A 专业）：随包内置、秒级就绪，支持原生 float32 双声道输入，纯 CPU 即可快速出稿。
  - **ByteDance High-Res Piano**（B 标准）：纯 PyTorch 内嵌 CRNN 高分辨率钢琴与踏板模型。
- **双旗舰 BS-RoFormer + Demucs 音源分离**：
  - 支持 **BS-RoFormer 6 轨（S 旗舰）**（含独立钢琴与吉他轨）、**BS-RoFormer 4 轨（A+ 次旗舰）**、**Demucs `htdemucs_ft`（B 标准）** 与 **Demucs `htdemucs`（C 轻量）**；
  - 支持多轨独立试听、独奏（S）/ 静音（M）/ 圆点勾选混合试听，以及多格式（WAV / FLAC / MP3 / OGG）单轨或全选导出。
- **Tauri 2 专业深色工作台与纯净试听链路**：
  - 深海黑曜石主题支持自由拖拽排序工作区、同步缩放双波形与钢琴卷帘、滚轮上下翻找音域、右键长按左右平铺、BPM 自动侦测与修音微调抽屉；
  - **CC64 延音踏板全链路保留**：从转写、后处理、MIDI 导出直到预览合成全程保留延音信息；
  - **2x 过采样纯净软波表与 Web Audio 无爆音传输**：内部 88.2kHz 过采样 + 63 抽头线性相位 FIR 抗混叠抽取消除低音阶梯杂音；播放总线配备 `AudioContext` 限幅器与 `linearRampToValueAtTime` 平滑寻址，消除原曲/MIDI 混音削波与快进/后退爆音；
  - 支持最小化到系统托盘，避免误触退出中断长任务。
- **智能覆盖安装与软件内一键静默更新**：
  - 安装包通过注册表自动识别已有安装路径与版本，同版本可一键无损重装；覆盖/更新时 **100% 保留 `.venv` 运行环境、已下载模型权重、设置与工程数据**；
  - 内置 **Ed25519 数字签名 + SHA256 + PE 结构头三重校验**的软件内更新器：检查版本 -> 下载更新 -> 二次确认后 `/VERYSILENT` 零向导界面静默升级并自动重启。

---

## 安装与使用

### 安装步骤

1. 前往 [Releases](https://github.com/licawaca/omip/releases/latest) 下载 **`omip_Setup.exe`**（约 31.6 MB）。  
   安装包仅包含程序源码、`omip.exe` 原生宿主、内置 `uv.exe` 与 `MuseScore_General.sf3` 音色库，不含 PyTorch / CUDA 与模型权重。
2. 双击运行安装向导：
   - 首次安装默认路径为 `%LOCALAPPDATA%\Programs\omip`（无需管理员权限，可自定义）；若本机已安装旧版/同版，向导自动带出原安装目录并执行无损覆盖。
   - 向导通过 WMI 读取本机显卡型号并自动预选 PyTorch 运行档位（可手动改选）：

     | 硬件 | 推荐档位 |
     | --- | --- |
     | RTX 50 系（Blackwell） | `cu128` |
     | GTX 10 / 16 系、RTX 20 ~ 40 系 | `cu124` |
     | AMD / Intel 核显 / 无独显 | `cpu` |

   - 下载源默认「国内加速镜像」（南京大学 PyTorch 镜像优先，官方源兜底），可切换为「官方源」。
3. 点击「安装」后自动配置独立环境，无需预先安装 Python：
   - 随包 `bin\uv.exe` 自动准备 Python 3.12 虚拟环境 `.venv`；
   - 按所选档位增量补齐缺失依赖（PyTorch wheel 使用 `curl` 支持断点续传）；
   - 结束前自动执行 `bootstrap\check_env.py` 校验全部依赖完整通过。
4. 安装收尾创建桌面与开始菜单快捷方式 **omip**，以及开始菜单里的「**切换显卡或修复环境**」入口；覆盖安装或更新不会清除任何用户数据。

### 启动自检与硬件兜底

- Tauri 2 桌面宿主 **`omip.exe`** 启动前静默校验 `.venv` 与依赖完整性并维护三把并发互斥锁，通过 Windows Job Object 托管独立 Python AI 后端子进程（退栈或强制取消时内核级释放显存，并支持无感重启重连）。
- 设备模式设为「自动（优先 CUDA）」时，`src/midi_ai/core/gpu.py` 会实跑 CUDA 矩阵乘与 `torch.fft.rfft` 算子探针；遇到驱动过旧、算子不匹配或显存不足时自动降低分段规格或无感切回 CPU。

---

## 模型与下载

打开顶部「**模型中心**」按需下载权重（支持自定义模型存放目录，下载后可全程离线运行）：

- **国内源优先 + 多线程并发**：分离模型优先走魔搭社区（ModelScope），开源钢琴旗舰模型优先走国内 HF 镜像（`hf-mirror.com` / `hf-cdn.sufy.com`），官方源兜底；大文件启用 **6 线程 x 2 MB Range 并发下载**、慢源自动切换与完整性校验。

| 模型 | 类别 | 等级 / 显存 | 体积 | 说明 |
| --- | --- | --- | --- | --- |
| **Ensemble Pro** | 钢琴转写（三模型融合） | S 旗舰 · 4G+ | 免单独下载 | 串行融合 Transkun 2.0 + Aria-AMT + ByteDance High-Res，综合精度最高 |
| **MuScriptor Medium** | 钢琴 / 多乐器大模型 | S 旗舰 · 6G+ | 约 1.2 GB | CC BY-NC 4.0（需配置免费 HF Read Token），声学防漏与时序校准表现优秀 |
| **Aria-AMT** | 钢琴转写（真实录音） | A+ 次旗舰 · 4G+ | 约 426 MB | 百万级真实录音训练，长曲防截断与弱音防误删专项优化 |
| **Transkun 2.0** | 钢琴转写（极速主力） | A 专业 · 纯 CPU | 约 54 MB | 随包内置点下载秒级就绪，原生 float32 直喂 |
| **ByteDance High-Res** | 钢琴转写（古典和弦） | B 标准 · 4G+ | 约 165 MB | 纯 PyTorch 内嵌 CRNN 推理，古典复调与踏板稳定 |
| **BS-RoFormer 6 轨** | 音轨分离（含钢琴） | S 旗舰 · 6G+ | 约 667 MB | 拆出钢琴 / 吉他 / 人声 / 鼓组 / 贝斯 / 其他 6 轨，混奏扒谱首选 |
| **BS-RoFormer 4 轨** | 音轨分离（超精分离） | A+ 次旗舰 · 6G+ | 约 503 MB | MUSDB18 高精度 4 轨模型，信噪比显著高于传统 Demucs |
| **Demucs `htdemucs_ft`** | 音轨分离（经典高质） | B 标准 · 6G+ | 约 321 MB | 经典 4 模型集成 4 轨权重，适合对比试听 |
| **Demucs `htdemucs`** | 音轨分离（轻量兜底） | C 轻量 · 4G / CPU | 约 80 MB | 省空间轻量 4 轨模型，适合低配或快速试听 |

---

## FFmpeg（推荐自行安装）

因许可证原因，安装包**不捆绑 FFmpeg**。如需解码 MP3 / FLAC / M4A / OPUS 等非 WAV 音频格式，推荐安装 LGPL 构建：

```powershell
winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
```

安装后确保 `ffmpeg.exe` 位于系统 `PATH` 即可（未安装不阻断启动，仅部分非 WAV 格式解码受限）。

---

## 常见问题

**1. 为什么安装包只有约 31.6 MB，首次安装时却要下载数 GB 运行库？**  
不同显卡对应的 PyTorch 构建不同（RTX 50 系为 `cu128`，GTX 10 ~ RTX 40 系为 `cu124`，无独显为 `cpu`），因此安装包只打包源码、Tauri 2 宿主、`MuseScore_General.sf3` 音色库与 `uv.exe`，首次安装阶段按本机显卡拉取对应运行库。已存在 `.venv` 的覆盖更新不会重新下载。

**2. 没有 NVIDIA 独显可以用吗？**  
可以。安装向导会自动预选 `cpu` 档位，内置的 Transkun 2.0 在纯 CPU 环境下即可完成钢琴转写。

**3. 如何切换显卡档位、修复环境或检查版本更新？**  
打开开始菜单 `omip` 目录下的「切换显卡或修复环境」，即可重新选择 `cu128` / `cu124` / `cpu` 档位并增量校验或补齐依赖；在软件右上角「设置与更新」页面可直接点击「检查更新」，检测到新版本后支持签名校验与无界面静默升级。

---

## 开发者指南

### 本地开发环境

```powershell
# 1. Python 后端环境
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe bootstrap\check_env.py

# 2. 构建前端产物（React 19 + Vite + Tailwind）
npm --prefix frontend install
npm --prefix frontend run typecheck
npm --prefix frontend run build

# 3. 编译或调试 Tauri 2 Rust 宿主
cargo test --manifest-path src-tauri\Cargo.toml
cargo build --manifest-path src-tauri\Cargo.toml --release --features custom-protocol
```

运行全量分层自动化测试（`core` + `server` + `frontend` + `rust`）：

```powershell
.venv\Scripts\python.exe tools\run_all_tests.py
```

### 构建 Windows 安装包与签名更新清单

需本机已安装 [Inno Setup 6](https://jrsoftware.org/isinfo.php)、Rust 工具链、Node.js 及 `uv`：

```powershell
powershell -ExecutionPolicy Bypass -File build\build_installer.ps1
```

脚本会依次构建 `frontend/dist` 与 `src-tauri/target/release/omip.exe` -> 暂存合法发行文件（自动排除 `gui\`、`__pycache__`、模型权重等）-> 调用 `ISCC.exe` 输出 `dist_installer\omip_Setup.exe`、`omip_Setup.exe.sha256` 与 `latest.json`（若本机配置了发布私钥，将自动签发并验证 `latest.json` 的 Ed25519 数字签名）。

---

## 目录结构

```text
main.py                    Python AI 后端启动入口（支持 --server / 离线自检）
bootstrap/                 环境自检与增量配置脚本（check_env.py / setup.ps1）
build/                     Inno Setup 打包脚本（build_installer.ps1 / installer.iss）
frontend/                  Tauri 2 Web 前端（React 19 + TypeScript + Vite + Tailwind）
src-tauri/                 Tauri 2 Rust 桌面宿主（Win32 Job Object / 三锁 / 静默更新跳板）
src/midi_ai/
  config.py                路径 / 模型配置 / 设置与 DPAPI 密钥存储
  core/                    separation / roformer / piano_engines / task_runner / updater / playback
  server/                  FastAPI REST + Range 音频流 + WebSocket 首帧鉴权接口
  resources/               omip SVG 矢量标识 / app_icon / MuseScore_General.sf3 / 许可声明
tools/                     分层测试入口（run_all_tests.py）与基准脚本
tests/                     core / server / E2E 自动化回归测试套件
```

---

## 许可证

- 本项目源码与安装包：**omip 非商业使用许可协议（仅限非商业使用，禁止销售 / 售卖）**（见 [LICENSE](LICENSE)）
- 内置音色库 `MuseScore_General.sf3`：见 `src/midi_ai/resources/licenses/MuseScore_General_License.md`
- Aria-AMT 推理适配署名（Apache-2.0）：见 `src/midi_ai/resources/licenses/Aria_AMT_Apache2_Notice.md`
- 全部第三方依赖与模型权重许可清单：见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
