<div align="center">

<img src="src/midi_ai/resources/icons/app_icon.png" width="88" alt="omip" />

# omip

Windows 桌面端音频转 MIDI、音源分离与钢琴扒谱工具 (Audio to MIDI / Piano Transcription)

[![Windows](https://img.shields.io/badge/Platform-Windows%2010%2F11%20(64--bit)-0078D6?style=flat-square)](https://github.com/licawaca/omip/releases/latest)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square)](https://www.python.org/)
[![PySide6](https://img.shields.io/badge/GUI-PySide6-41CD52?style=flat-square)](https://doc.qt.io/qtforpython-6/)
[![Release](https://img.shields.io/github/v/release/licawaca/omip?style=flat-square&label=Release&color=blue)](https://github.com/licawaca/omip/releases/latest)
[![License](https://img.shields.io/badge/License-Non--Commercial-orange?style=flat-square)](LICENSE)

[下载安装包 (v0.1.0)](https://github.com/licawaca/omip/releases/download/v0.1.0/omip_Setup.exe) · [Releases](https://github.com/licawaca/omip/releases/latest) · [安装与使用](#安装与使用) · [模型与下载](#模型与下载) · [常见问题](#常见问题) · [开发者指南](#开发者指南) · [许可证](#许可证)

</div>

---

omip 是一个运行于 Windows 10 / 11（64 位）本地的音频转 MIDI 与分轨扒谱桌面工具，可以把 MP3 / WAV / FLAC 等常见音频转成钢琴 MIDI：导入音频 -> 音轨分离 -> 钢琴转写 -> 钢琴卷帘预览与 BPM / 版本切换 -> 实时混音试听与导出标准 MIDI / 分轨音频。

有 NVIDIA 独显时自动开启 CUDA 加速；无独显、核显或老驱动环境自动无感回退到 CPU，使用内置的 **Transkun 2.0** 也能正常出稿。

> 仓库只包含源码与内置软波表音色库，**不包含模型权重、PyTorch / CUDA 运行库和 FFmpeg**。  
> 安装向导会按本机显卡档位自动配置匹配依赖；模型权重可在软件内按需下载后离线运行。

## 主要功能

- **双钢琴转写引擎**：
  - **Transkun 2.0**（主力 · 默认）：随包内置，纯 CPU 即可快速出稿；对干净独奏与分离钢琴轨的起止节奏、力度还原准确。
  - **Aria-AMT**（旗舰）：基于 EleutherAI 百万级真实录音训练，面对网录翻弹、大混响和不同音色时延音更自然。
  - 工作台支持一键切换引擎，并在设置页调节转写阈值与后处理参数。
- **三档音源分离（Demucs）**：支持 `htdemucs_6s`（6 轨，含独立钢琴与吉他轨）、`htdemucs`（标准 4 轨）和 `htdemucs_ft`（4 模型集成高质版），支持分轨试听、静音/独奏、混音及单独导出 WAV / FLAC / MP3 / OGG。
- **工作台与可视化预览**：包含工作台、任务队列、模型管理与设置 4 个页面；原曲波形时间轴与钢琴卷帘同步缩放滚动，支持播放头点击/拖动定位、BPM 自动侦测与手动微调、原始/后处理版本对比；支持 17 种常见音频扩展名导入（非 WAV 格式需系统安装 FFmpeg）。
- **内置软波表实时试听**：内置 `MuseScore_General.sf3`（支持自定义 SoundFont），支持原曲与 MIDI 混音比例调节和主输出音量控制。
- **显存管理与深色界面**：按显存自动推荐模型组合，加载新 GPU 模型前自动释放旧权重，降低 4G / 6G / 8G 显卡 OOM 风险；原生深色界面适配 Windows 11 暗色标题栏。

<!-- 如需展示界面截图，可将 main.png / models.png 放至 docs/screenshots/ 并取消下方注释：
## 界面预览

![主界面](docs/screenshots/main.png)
![模型页](docs/screenshots/models.png)
-->

---

## 安装与使用

### 安装步骤

1. 前往 [Releases](https://github.com/licawaca/omip/releases/latest) 下载 **`omip_Setup.exe`**（约 30.28 MB）。  
   安装包体积来自程序源码、内置 `uv.exe` 依赖管理器与 `MuseScore_General.sf3` 音色库，不含 PyTorch / CUDA 与模型权重。
2. 双击运行安装向导：
   - 选择安装位置（默认 `%LOCALAPPDATA%\Programs\omip`，无需管理员权限，可自由修改）。
   - 向导通过 WMI 读取本机显卡型号并自动预选 PyTorch 运行档位（可手动改选）：

     | 硬件 | 推荐档位 |
     | --- | --- |
     | RTX 50 系（Blackwell） | `cu128` |
     | GTX 10 / 16 系、RTX 20 ~ 40 系 | `cu124` |
     | AMD / Intel 核显 / 无独显 | `cpu` |

   - 下载源默认「国内加速镜像」（南京大学 PyTorch 镜像优先，官方源兜底），可切换为「官方源」。
3. 点击「安装」后自动配置独立环境，无需预先安装 Python：
   - 随包 `bin\uv.exe` 自动准备 Python 3.12 虚拟环境 `.venv`；
   - 按所选档位增量补齐缺失依赖（约 3 GB 的 PyTorch wheel 使用 `curl` 支持断点续传，中断重开不重头下载）；
   - 结束前自动执行 `bootstrap\check_env.py` 校验全部依赖完整通过。
4. 安装收尾创建桌面与开始菜单快捷方式 **omip**，以及开始菜单里的「**切换显卡或修复环境**」入口；卸载时会自动清理 `.venv`。

### 启动自检与硬件兜底

- 桌面启动器 **`omip.exe`**（约 50 KB，无黑框）启动前静默运行 `bootstrap\check_env.py --quiet`，依赖完整直接拉起主界面，缺失时弹窗引导自动增量补齐。
- 设备模式设为「自动（优先 CUDA）」时，`src/midi_ai/core/gpu.py` 会实跑 CUDA 矩阵乘与 `torch.fft.rfft` 算子探针；遇到驱动过旧、算子不匹配或显存不足时自动无感切回 CPU，不闪退。

---

## 模型与下载

打开左侧「**模型**」页按需下载权重，下载后可全程离线运行：

- 顶部「**配置推荐**」根据本机显存自动匹配精简组合，支持一键下载（自动跳过已下载项）。
- 模型分为「钢琴转写模型」与「音轨分离模型」两类，并标注「推荐 / 可选 / 显存偏紧」；分离模型选择会自动持久化。
- 支持自定义模型存放目录；下载器策略如下：
  - **国内源优先**：分离模型优先走魔搭社区（ModelScope），钢琴旗舰模型优先走国内 HF 镜像（`hf-mirror.com` / `hf-cdn.sufy.com`），官方源兜底；
  - **多线程分片并发**：大文件启用 **6 线程 x 2 MB Range 并发下载**，按序滑动窗口落盘到 `.part`；
  - **智能代理与慢源切换**：重定向逐跳按目标域名独立判断直连或系统代理；持续过慢时保留 `.part` 断点并切换备用源；
  - **完整性校验**：落盘前校验文件长度、`.safetensors` / PyTorch ZIP 结构与 SHA256。

| 模型 | 类别 | 推荐档位 | 体积 | 说明 |
| --- | --- | --- | --- | --- |
| **Transkun 2.0** | 钢琴转写（主力 · 默认） | 纯 CPU | 约 54 MB | 随包内置秒级就绪；对干净独奏与分离钢琴轨起止节奏、力度还原准确，速度极快 |
| **Aria-AMT** | 钢琴转写（旗舰） | 4G+ | 约 446 MB | EleutherAI 百万级真实录音训练，面对网录翻弹、大混响和不同琴色更稳、延音更自然 |
| **Demucs 6s (`htdemucs_6s`)** | 音轨分离（默认推荐） | 4G+ | 约 52 MB | 6 轨分离，独立拆出「钢琴」与「吉他」轨，扒钢琴首选 |
| **Demucs (`htdemucs`)** | 音轨分离（标准） | 4G+ | 约 80 MB | 标准 4 轨（人声 / 鼓 / 贝斯 / 其他），速度最快 |
| **Demucs 精调版 (`htdemucs_ft`)** | 音轨分离（高质） | 6G+ | 约 320 MB | 4 模型集成，人声与伴奏漏音更少更干净，显存不足时自动降档 |

---

## FFmpeg（推荐自行安装）

因许可证原因，安装包**不捆绑 FFmpeg**。如需解码 MP3 / FLAC / M4A / OPUS 等非 WAV 音频格式，推荐安装 LGPL 构建：

```powershell
winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
```

安装后确保 `ffmpeg.exe` 位于系统 `PATH` 即可（未安装不阻断启动，仅部分非 WAV 格式解码受限）。

---

## 常见问题

**1. 为什么安装包只有约 30 MB，安装时却要下载约 3 GB 依赖？**  
不同显卡对应的 PyTorch 构建不同（RTX 50 系为 `cu128`，GTX 10 ~ RTX 40 系为 `cu124`，无独显为 `cpu`），因此安装包只打包源码、内置音色库与 `uv.exe`，安装阶段按本机显卡拉取对应运行库。下载支持字节级断点续传，中断后重开会从断点继续。

**2. 没有 NVIDIA 独显可以用吗？**  
可以。安装向导会自动预选 `cpu` 档位，内置的 Transkun 2.0 在纯 CPU 环境下即可完成钢琴转写。

**3. 如何切换显卡档位或修复环境？**  
打开开始菜单 `omip` 目录下的「切换显卡或修复环境」，即可重新选择 `cu128` / `cu124` / `cpu` 档位并增量校验或补齐依赖。

---

## 开发者指南

### 本地开发环境

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py                # 启动桌面端
.venv\Scripts\python.exe main.py --selftest     # 离线链路自检
.venv\Scripts\python.exe main.py --gui-selftest # GUI 启动自检
```

依赖完整性自检：

```powershell
.venv\Scripts\python.exe bootstrap\check_env.py
.venv\Scripts\python.exe bootstrap\check_env.py --json --quiet
```

运行全量自动化测试（41 项测试文件）：

```powershell
.venv\Scripts\python.exe tools\run_all_tests.py
```

### 构建 Windows 安装包（Inno Setup 6）

需本机已安装 [Inno Setup 6](https://jrsoftware.org/isinfo.php)（`winget install JRSoftware.InnoSetup`）及 `uv`：

```powershell
powershell -ExecutionPolicy Bypass -File build\build_installer.ps1
```

脚本会编译 `bootstrap\launcher.cs` -> 暂存合法发行文件（自动排除 `__pycache__`、模型权重、`tools/ffmpeg` 等）-> 调用 `ISCC.exe` 输出 `dist_installer\omip_Setup.exe`。

---

## 目录结构

```text
main.py                    启动入口
bootstrap/                 环境自检 / 增量安装脚本 / 轻量启动器源码
build/                     Windows 安装包构建脚本（Inno Setup）
src/midi_ai/               主程序
  app.py                   应用入口与窗口初始化
  config.py                路径 / 模型源配置 / 权重完整性校验
  core/                    模型管理、多线程下载器、GPU 探针、转写与分离引擎
  gui/                     PySide6 界面（pages / widgets / style）
  resources/               应用图标、内置音色库与合规许可文件
tools/                     全量测试脚本与图标生成工具
tests/                     自动化回归测试套件
```

---

## 许可证

- 本项目源码与安装包：**omip 非商业使用许可协议（仅限非商业使用，禁止销售 / 售卖）**（见 [LICENSE](LICENSE)）
- 内置音色库 `MuseScore_General.sf3`：见 `src/midi_ai/resources/licenses/MuseScore_General_License.md`
- Aria-AMT 推理适配署名（Apache-2.0）：见 `src/midi_ai/resources/licenses/Aria_AMT_Apache2_Notice.md`
- 全部第三方依赖与模型权重许可清单：见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
