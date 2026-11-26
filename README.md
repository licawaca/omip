<div align="center">

<img src="src/midi_ai/resources/icons/app_icon.png" width="96" alt="omip icon" />

# omip

**Windows 桌面端 AI 音频分轨与钢琴扒谱 MIDI 工具**  
*AI-Powered Audio Stem Separation & Piano-to-MIDI Studio for Windows*

[![Windows](https://img.shields.io/badge/Platform-Windows%2010%2F11%20(64--bit)-0078D6?style=flat-square&logo=windows)](https://github.com/licawaca/omip/releases/latest)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PySide6](https://img.shields.io/badge/GUI-PySide6-41CD52?style=flat-square&logo=qt&logoColor=white)](https://doc.qt.io/qtforpython-6/)
[![Release](https://img.shields.io/github/v/release/licawaca/omip?style=flat-square&label=Release&color=blue)](https://github.com/licawaca/omip/releases/latest)
[![License](https://img.shields.io/badge/License-Non--Commercial-orange?style=flat-square)](LICENSE)

[立即下载安装包 (v0.1.0)](https://github.com/licawaca/omip/releases/download/v0.1.0/omip_Setup.exe) · [查看全部 Releases](https://github.com/licawaca/omip/releases/latest) · [常见问题](#-常见问题faq) · [开发者指南](#-开发者指南) · [许可证](#-许可证与合规说明)

</div>

---

**omip** 是一款面向 Windows 10 / 11（64 位）的本地化音频分轨与钢琴扒谱桌面软件，开箱即用：

```text
导入音频 / 视频音轨  ─▶  AI 音源分离（Demucs） ─▶  钢琴扒谱转写（Transkun 2.0 / Aria-AMT）
        │                                                       │
        ▼                                                       ▼
 导出分轨 WAV/FLAC/MP3/OGG    ◀─   钢琴卷帘可视化编辑 + 内置音色实时混音试听   ─▶  导出标准 MIDI
```

有 NVIDIA 独显时自动开启 CUDA 加速；无独显、核显或老旧驱动环境自动无感回退至 CPU，使用内置 **Transkun 2.0** 也能流畅出稿。

> **发行说明**：仓库仅包含源代码与内置软波表音色库，**不包含大模型权重、PyTorch / CUDA 运行库与 FFmpeg**。  
> 安装向导会根据本机显卡自动配置匹配的运行环境，支持国内镜像加速与断点续传；模型权重可在软件内一键按需下载。

---

## ✨ 核心特性

- **双钢琴转写引擎**
  - **Transkun 2.0**（主力 · 默认）：随包内置、秒级就绪，CPU 即可流畅运行；对干净独奏与分离钢琴轨的起止节奏、力度还原精准且速度极快。
  - **Aria-AMT**（旗舰）：基于 EleutherAI 百万级真实录音训练，面对网录翻弹、大混响和复杂音色时更稳健、延音更自然。
  - 工作台支持一键切换引擎，并可在设置页精细调节转写阈值与后处理参数。
- **三档 AI 音源分离（Demucs）**
  - 支持 `htdemucs_6s`（6 轨分离，含独立 **钢琴 / 吉他** 轨，扒钢琴首选）、`htdemucs`（标准 4 轨）与 `htdemucs_ft`（4 模型集成高质精调版）。
  - 支持分轨独立试听、静音/独奏、混音以及单独导出 `WAV` / `FLAC` / `MP3` / `OGG`。
- **可视化工作台与实时试听**
  - **四大功能页面**：工作台、任务队列与缓存清理、模型管理、设置。
  - **同步时间轴**：原曲波形时间轴与 MIDI 钢琴卷帘联动缩放和滚动，内置 BPM 侦测与节拍对齐。
  - **钢琴卷帘编辑**：支持音符起止、音高、力度编辑与后处理，支持 17 种常见音频格式导入（`.wav` / `.mp3` / `.flac` / `.ogg` / `.m4a` / `.aac` / `.opus` / `.wma` / `.aiff` 等，非 WAV 格式需本机配置 FFmpeg）。
  - **即点即听与混音**：内置 `MuseScore_General.sf3` 软波表音色库（亦支持自定义 SoundFont），顶部播放栏支持原曲 ↔ MIDI 混音比例平滑调节与主输出音量控制。
- **全硬件自适配与显存保护**
  - 按显卡显存自动匹配推荐模型组合；加载新 GPU 模型前自动释放旧权重，实现单模型驻留，显著降低 4G / 6G / 8G 显卡 OOM 风险。
  - 原生深色主题界面，自动适配 Windows 11 沉浸式暗色标题栏。

<!-- 如需展示界面截图，可将 main.png / models.png 放至 docs/screenshots/ 并取消下方注释：
## 📸 界面预览

![主界面](docs/screenshots/main.png)
![模型页](docs/screenshots/models.png)
-->

---

## 🚀 一、普通用户：安装与使用

### 1. 下载与安装

1. 前往 [**Releases 页面**](https://github.com/licawaca/omip/releases/latest) 下载 **`omip_Setup.exe`**（约 **30.27 MB**）。
   > 安装包体积来自程序源码、内置 `uv.exe` 依赖管理器与 `MuseScore_General.sf3` 音色库，不包含 PyTorch / CUDA 与模型权重。
2. 双击运行安装向导：
   - **选择安装位置**：默认安装到 `%LOCALAPPDATA%\Programs\omip`，无需管理员权限，可自由修改目录。
   - **硬件与下载源自动预选**：向导通过 WMI 读取本机显卡型号并自动预选 PyTorch 运行档位（也可手动改选）：
     | 本机硬件 | 推荐运行档位 | 说明 |
     | --- | :---: | --- |
     | **RTX 50 系（Blackwell）** | `cu128` | PyTorch CUDA 12.8 加速 |
     | **GTX 10 / 16 系、RTX 20 ～ 40 系** | `cu124` | PyTorch CUDA 12.4 加速 |
     | **AMD / Intel 核显 / 无独显** | `cpu` | 纯 CPU 推理运行 |
   - **下载源**：默认勾选「**国内加速镜像**」（南京大学 PyTorch 镜像优先，官方源兜底），可切换为「官方源」。
3. 点击「安装」后自动配置独立运行环境（无需预先安装 Python）：
   - 随包 `bin\uv.exe` 自动创建独立的 Python 3.12 虚拟环境 `.venv`；
   - 按所选档位增量补齐缺失依赖（约 3 GB 的 PyTorch wheel 使用 `curl` 支持**字节级断点续传**，网络中断重开无需从头下载）；
   - 安装收尾自动执行 `bootstrap\check_env.py` 复验全部核心依赖完整通过。
4. 安装完成后自动创建桌面与开始菜单快捷方式 **omip**，以及开始菜单中的「**切换显卡或修复环境**」入口；卸载时会自动清理 `.venv`，不留残余环境。

### 2. 每次启动自检与全硬件兜底

- **无黑框轻量启动**：双击桌面 **`omip.exe`**（约 50 KB）时，启动前静默运行 `bootstrap\check_env.py --quiet`，依赖完整直接拉起主界面，缺失时弹窗引导自动增量补齐。
- **运行时 GPU 算子探针**：设备模式设为「自动（优先 CUDA）」时，`src/midi_ai/core/gpu.py` 会实跑 CUDA 矩阵乘与 `torch.fft.rfft` 算子探针；遇到驱动过旧、算子不匹配或显存不足时自动无感切回 CPU，避免闪退。

---

## 🧠 二、模型管理与高速下载

安装完成后打开左侧「**模型**」页，即可按需初始化或下载模型权重（下载后全程离线运行）：

- **一键配置推荐**：顶部「配置推荐」根据本机显存自动匹配精简组合，一键补齐所需模型（自动跳过已就绪项）。
- **分类清晰 & 记忆选择**：分为「钢琴转写模型」与「音轨分离模型」两类，明确标注「推荐 / 可选 / 显存偏紧」；分离模型选择会自动持久化。
- **自定义目录 & 加速容错下载器**：
  - 支持自定义模型存放路径；
  - **国内源优先**：分离模型优先走魔搭社区（ModelScope），钢琴旗舰模型优先走国内 HF 镜像（`hf-mirror.com` / `hf-cdn.sufy.com`），官方源兜底；
  - **多线程分片并发**：大文件自动启用 **6 线程 × 2 MB Range 并发下载**，按序滑动窗口落盘至 `.part`，突破单连接限速；
  - **智能代理与慢源切换**：逐跳按目标域名独立判断直连或系统代理；持续过慢时自动保留 `.part` 断点并切换备用源；
  - **完整性闸门**：落盘前校验文件长度、`.safetensors` / PyTorch ZIP 结构与 SHA256，防止残缺权重损坏推理。

| 模型 | 类别 | 推荐显存 | 体积 | 特点与适用场景 |
| --- | --- | :---: | :---: | --- |
| **Transkun 2.0** | 钢琴转写（主力 · 默认） | 纯 CPU | 约 54 MB | 随包内置秒级就绪；对干净独奏与分离钢琴轨的起止节奏、力度还原极准，推理极快 |
| **Aria-AMT** | 钢琴转写（旗舰） | 4G+ | 约 446 MB | EleutherAI 百万级真实录音训练，面对网录翻弹、大混响和复杂音色更稳、延音更自然 |
| **Demucs 6s (`htdemucs_6s`)** | 音轨分离（默认推荐） | 4G+ | 约 52 MB | 6 轨分离，独立拆出「钢琴」与「吉他」轨，扒钢琴首选 |
| **Demucs (`htdemucs`)** | 音轨分离（标准） | 4G+ | 约 80 MB | 标准 4 轨（人声 / 鼓 / 贝斯 / 其他），分离速度最快 |
| **Demucs 精调版 (`htdemucs_ft`)** | 音轨分离（高质） | 6G+ | 约 320 MB | 4 模型集成，人声与伴奏漏音更少更干净，显存不足时自动降档 |

---

## 🎬 三、FFmpeg（推荐安装）

因许可证合规原因，安装包**不捆绑 FFmpeg**。如需导入/导出 `MP3`、`FLAC`、`M4A`、`OPUS` 或从视频中提取音轨，推荐安装 LGPL 构建版 FFmpeg：

```powershell
winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
```

安装后确保 `ffmpeg.exe` 位于系统 `PATH` 中即可（未安装不影响软件启动，仅部分非 WAV 格式解码受限）。

---

## ❓ 四、常见问题（FAQ）

<details>
<summary><strong>1. 为什么安装包只有 ~30 MB，安装过程却需要联网下载约 3 GB 依赖？</strong></summary>

为了避免分发数 GB 的臃肿整合包并适配不同代际显卡（RTX 50 系需要 `cu128`、GTX 10 ~ RTX 40 系需要 `cu124`、无独显需要 `cpu`），安装包仅打包了程序源码、内置音色库和 `uv.exe` 管理器，在安装阶段按你的显卡精确拉取对应版本的 PyTorch。下载采用 `curl` 断点续传，若中途断开只需重新运行即可续接。
</details>

<details>
<summary><strong>2. 没有 NVIDIA 独立显卡（仅核显或 AMD 显卡）可以使用吗？</strong></summary>

可以。安装向导会自动为你预选 `cpu` 档位；软件内置的 **Transkun 2.0** 在纯 CPU 下即可流畅完成钢琴扒谱转写。
</details>

<details>
<summary><strong>3. 更换显卡或依赖安装中断后如何切换档位 / 修复环境？</strong></summary>

可在 Windows 开始菜单的 `omip` 文件夹中点击「**切换显卡或修复环境**」，即可重新选择 `cu128` / `cu124` / `cpu` 档位并增量校验或补齐缺失依赖，无需重装软件。
</details>

<details>
<summary><strong>4. 软件及其生成的 MIDI 是否可用于商业用途？</strong></summary>

本软件自身源码及安装包采用 **omip 非商业使用许可协议**，严禁销售、付费分发或收费代装本软件；但你使用本软件处理自己合法拥有版权或已获授权的音频所生成的 MIDI / 分轨文件，其权益归原音频权利人及用户依法享有，详情见 [LICENSE](LICENSE)。
</details>

---

## 🛠️ 五、开发者指南

### 本地开发环境与自检

```powershell
# 1. 创建虚拟环境并安装依赖（推荐 Python 3.12）
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. 启动与自检
.venv\Scripts\python.exe main.py                # 启动桌面端
.venv\Scripts\python.exe main.py --selftest     # 离线推理链路自检
.venv\Scripts\python.exe main.py --gui-selftest # GUI 启动自检

# 3. 环境依赖完整性校验
.venv\Scripts\python.exe bootstrap\check_env.py
.venv\Scripts\python.exe bootstrap\check_env.py --json --quiet
```

### 运行全量自动化测试（40 项测试套件）

```powershell
.venv\Scripts\python.exe tools\run_all_tests.py
```

### 构建 Windows 安装包（Inno Setup 6）

需本机已安装 [Inno Setup 6](https://jrsoftware.org/isinfo.php)（`winget install JRSoftware.InnoSetup`）及 `uv`（放于 `bin\uv.exe` 或加入 `PATH`）：

```powershell
powershell -ExecutionPolicy Bypass -File build\build_installer.ps1
```

脚本会自动编译 `bootstrap\launcher.cs` → 暂存合法发行文件（自动排除 `__pycache__`、模型权重、`tools/ffmpeg` 等）→ 调用 `ISCC.exe` 输出 `dist_installer\omip_Setup.exe`。

---

## 📁 六、目录结构

```text
main.py                    启动入口（支持 --selftest / --gui-selftest）
bootstrap/                 环境自检（check_env.py）、增量安装脚本（setup.ps1）与轻量启动器源码（launcher.cs）
build/                     Windows 安装包构建脚本（build_installer.ps1 / installer.iss）
src/midi_ai/               主程序源代码
  app.py                   应用入口与窗口初始化
  config.py                路径、硬件档位、下载源配置与权重完整性校验
  core/                    模型管理、多线程下载器、GPU 探针、转写（Transkun/Aria-AMT）与分离引擎（Demucs）
  gui/                     PySide6 界面（pages / widgets / player / style）
  resources/               应用图标、内置音色库（MuseScore_General.sf3）与合规许可文件
tools/                     全量测试脚本与图标生成工具
tests/                     40 项自动化回归测试套件
```

---

## 📄 七、许可证与合规说明

- **本项目源码与安装包**：**omip 非商业使用许可协议**（仅限个人学习、研究与非商业用途，**严禁任何形式的销售 / 售卖 / 付费打包分发**），完整条款见 [LICENSE](LICENSE)。
- **内置音色库 `MuseScore_General.sf3`**：MIT 许可（FluidR3 音色库衍生，含完整署名），见 [`src/midi_ai/resources/licenses/MuseScore_General_License.md`](src/midi_ai/resources/licenses/MuseScore_General_License.md)。
- **Aria-AMT 推理适配署名**：Apache-2.0 许可，见 [`src/midi_ai/resources/licenses/Aria_AMT_Apache2_Notice.md`](src/midi_ai/resources/licenses/Aria_AMT_Apache2_Notice.md)。
- **全部第三方依赖与模型权重许可清单**：见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。
