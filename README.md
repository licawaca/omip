<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="src/midi_ai/resources/icons/omip_wordmark_dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="src/midi_ai/resources/icons/omip_wordmark_light.svg" />
  <img src="src/midi_ai/resources/icons/omip_wordmark_light.svg" width="210" alt="omip" />
</picture>

# omip

Windows 桌面端音频转 MIDI、音源分离与钢琴扒谱工作室（Audio to MIDI / Piano Transcription & Stem Separation）

**简体中文** | [English](README.en.md) | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md) | [Русский](README.ru.md)

[![Windows](https://img.shields.io/badge/Platform-Windows%2010%2F11%20(64--bit)-0078D6?style=flat-square)](https://github.com/licawaca/omip/releases/latest)
[![UI](https://img.shields.io/badge/UI-Tauri%202%20%2B%20React%2019-24C8DB?style=flat-square)](https://v2.tauri.app/)
[![Backend](https://img.shields.io/badge/Backend-FastAPI%20%2B%20PyTorch-3776AB?style=flat-square)](https://www.python.org/)
[![Languages](https://img.shields.io/badge/Languages-5%20Locales-10B981?style=flat-square)](README.en.md)
[![Release](https://img.shields.io/github/v/release/licawaca/omip?style=flat-square&label=Release&color=blue)](https://github.com/licawaca/omip/releases/latest)
[![License](https://img.shields.io/badge/License-Non--Commercial-orange?style=flat-square)](LICENSE)

[下载安装包 (v1.1.2)](https://github.com/licawaca/omip/releases/download/v1.1.2/omip_Setup.exe) · [Releases](https://github.com/licawaca/omip/releases/latest) · [v1.1.2 更新内容](#v112-更新内容) · [安装与使用](#安装与使用) · [模型与下载](#模型与下载) · [常见问题](#常见问题) · [开发者指南](#开发者指南) · [许可证](#许可证)

</div>

---

**omip** 是一个运行于 Windows 10 / 11（64 位）本地的音频转 MIDI 与音源分离桌面工作室，支持将 MP3 / WAV / FLAC / M4A / OGG 等常见音频本地高精转写为标准 MIDI 与五线谱（MusicXML），并拆分为独立分轨音频：导入音频 -> AI 声学体检与一键推荐 -> 原曲直转或两阶段超净分轨 -> 多模型融合扒谱与智能局部重扒 -> 同步五线谱 / 钢琴卷帘预览（含 CC64 延音踏板） -> 导出标准 MIDI / MusicXML / 多格式分轨。

> 仓库仅包含源码、图标矢量图与内置软波表音色库，**不包含模型权重、PyTorch / CUDA 运行库和 FFmpeg**。  
> 安装向导会按本机显卡档位自动配置匹配依赖；模型权重可在软件「模型中心」按需下载后离线运行。

---

## v1.1.2 更新内容

- **「检查更新」不再被 GitHub 限流卡死**：当 `api.github.com` 匿名配额用尽（HTTP 403）时，自动改用 `releases/latest` 跳转解析最新标签、直取发布资产中的 `latest.json`，并保留代理镜像回退；三条路径全部失败才报错，不再让 60 次/小时的匿名额度决定软件能否更新。
- **断网也有可信结论**：最近一次验签通过的清单会缓存 7 天，网络完全不可用时回退该缓存，并在界面上明确标注「离线清单」，不再只甩一句 `Failed to fetch`。
- **失败原因直给用户**：后端 `UpdaterError` 统一转为 503 + 可读 detail（如「HTTP 403（GitHub API 匿名配额用尽 / 触发限流）」），未捕获异常返回的 500 响应补齐 CORS 头，前端也不再重复读取响应体、不再把网络层异常吞成 `Failed to fetch`。
- **回归测试**：`tests/test_v1_updater.py` 新增配额耗尽回退、缓存回退、缓存过期拦截与诊断文案断言。

## v1.1.1 版本亮点回顾

- **钢琴卷帘缩放滑轨与颜色图例**：
  - 工具栏新增**横向缩放滑轨**，以播放头（或视口中心）为锚点无级放大 1x → 最大倍率，拖动即缩放，原有的 Ctrl+滚轮高倍缩放同样保留；
  - 新增**「图例」按钮**（悬停或点击展开），一次性说明卷帘配色：蓝色正常音符、黄框存疑音、亮黄重扒新增音、红色虚线疑似漏音、红框高危鬼音，并强化鼠标悬停提示（音高 / 时间区间 / 所属轨与轨色）。
- **轨色统一与历史工程归一化**：默认轨色由灰 `#8e8e98` 改为品牌蓝 `#5b9dff`，加载旧工程与会话时自动忽略历史灰色轨色，避免整条卷帘连同音符一起发灰难辨。
- **双手渲染模式复位修复**：重新渲染、局部重扒与会话恢复时强制回到 `both`，修复「上次切换过单右手 / 单左手后，重扒后的新音符仍只渲染单手，导致左手声部丢失或新音符听不到」。
- **AI 声学体检 schema v5（伴奏混音不再误判纯钢琴）**：
  - 代表窗口由 3 段 8 秒改为 **5 段 5 秒（15% / 35% / 55% / 72% / 88%）**，避免前奏与尾奏的短时独奏掩盖中段伴奏；
  - 新增 **deep_sub_ratio（<80 Hz）**、**floor_ratio（P15/P90 电平底比）** 与 **spectral_flatness_p90** 三项特征，「纯钢琴独奏」改为多项联合判定（打击感、低频、混响拖尾、频谱平坦度同时达标才直转），带贝斯铺底 / 弦乐垫的钢琴曲会自动改走两阶段分轨。
- **Ensemble Ultra 四模型鬼音二次净化**：对仅 2/4 平票且不含 `transkun` + `bytedance_hr` 双物理起音核心的弱组合，追加相对能量 + 局部谐波 SNR 声学复核，并过滤已由 ≥3 票确认的基音上方一个八度的弱泛音鬼影；四模型下单模型候选取最低力度 34，弱先验模型阈值上浮，进一步压住静音段与尾段杂散误触发。
- **模型中心 GGUF 状态细分**：GGUF 权重已下载但缺少 `omip-muscriptor-gguf.exe` 时，模型卡显示「权重已下 · 缺运行程序」黄色徽章与内联提示（N 卡可直接改用 PyTorch 版 MuScriptor Large / Medium，无需编译 Vulkan 二进制）。
- **场景预设选择器视觉收敛**：6 套工作流预设下拉改用与模型图例一致的圆点色标，仅在依赖未全部就绪时显示 `n/m` 计数，菜单更清爽。

回归覆盖：磁盘会话残留 `hand_render_mode="right"` 的恢复复位、历史 `#8e8e98` 灰轨色归一化、四模型弱单票鬼音拦截、带伴奏混音不判 `solo_piano`；`tools/check_i18n.py` 五语言 750 词条占位符 100% 对齐。

## v1.1.0 版本亮点回顾

- **5 语言全栈原生支持（简中 / English / 繁中 / 日本語 / Русский）**：
  - 软件 Web 工作台（5 语言 × 735 词条）、Windows 安装向导（按系统语言自动预选并支持切换）、`setup.ps1` 部署脚本以及 Tauri 系统托盘/原生弹窗全部本地化；
  - 首次交互安装完成后自动将向导选定语言写入初始配置；简体中文环境默认预选国内加速镜像，其余 4 种语言默认预选官方源。
- **多品牌显卡自动匹配与安全兜底**：
  - 自动识别 **NVIDIA CUDA**（RTX 50 系 `cu128`、GTX 10/16 与 RTX 20–40 系 `cu124`）、**AMD ROCm（实验性 Beta）**（Windows 11 下的 RX 7000 / 9000 / Radeon 880M / 890M / AI Max）以及 **Intel XPU（实验性 Beta）**（Arc 独显 / Core Ultra 核显）；
  - 加入 **Windows 11 版本守卫**（Win10 下的 AMD 新卡自动安全归入 `cpu`）与 **安装期自动降级保底**（`rocm`/`xpu` 下载或校验失败时自动重装纯 CPU 版 PyTorch）；运行时每次启动都会实跑矩阵乘 / `rfft` / `stft` 算子探针，异常时无感回退 CPU。
- **新一代两阶段超净分轨、去混响与大模型转写矩阵**：
  - **两阶段超净 6 轨分离**：新增 **BS-RoFormer HyperACE v2**（日常默认主力）、**BS-RoFormer Resurrection**（难啃厚混音备选）、**BS-RoFormer Revive 2**（超低人声串音）及 **ViperX 两阶段 6 轨**，并支持 **Mel-Band RoFormer 独立去混响预处理开关**；
  - **多引擎转写与 1.4B 旗舰模型低显存适配**：新增 **Ensemble Ultra**（四模型融合）与 **MuScriptor Large (1.4B)**（采用 BF16 纯流式加载策略避免大文件 `mmap` 崩溃，峰值显存约 3.5 GB 适配 8 GB 显卡）；升级 **Ensemble Pro**（加入管弦乐/多乐器 Aria 主导融合）；另集成 **Beat This**（节拍/强拍/拍号）、**BTC-ISMIR19**（170 类大词表和弦识别）、**RMVPE** 与 **ADTOF**；
  - **6 套一键场景预设 + AI 智能诊断 + 校准耗时预估（ETA）**：导入音频后约 1 秒完成轻量声学体检，结合本机硬件给出「硬件适配 / 最高精度」双推荐与预估耗时。
- **同步五线谱与智能局部重扒工作台**：
  - **一键选最近红区 + 局部重扒**：自动定位离播放进度线最近的存疑红区并推荐对应区域更合适的重扒模型；重扒完成后时间轴上方生成**淡黄色修复标记**，点击即可一键撤回、`Ctrl+Y` 恢复重扒，鼠标悬停高亮新音符（设置中支持开启常亮显示）；
  - **同步五线谱视图与单排紧凑工具栏**：五线谱随播放进度同步走带，支持 **MusicXML 乐谱导出**、61 键游戏适配、全链路 **CC64 延音踏板**保留与 2x 过采样软波表无爆音混音试听、智能空格键暂停/播放控制。
- **Tauri 2 轻量化桌面架构与签名无损更新**：
  - 彻底移除旧版 PySide6/Qt GUI（大幅精简安装依赖），采用 **Tauri 2（Rust）+ React 19 + 独立 Python 3.12 FastAPI 后端**（Windows Job Object 托管子进程与内核级显存释放）；
  - 内置 **Ed25519 数字签名 + SHA256 + PE 结构头三重校验**的一键静默更新，覆盖安装 100% 保留 `.venv` 运行环境、已下载模型权重、设置与工程数据。

---

## 安装与使用

### 安装步骤

1. 前往 [Releases](https://github.com/licawaca/omip/releases/latest) 下载 **`omip_Setup.exe`**（v1.1.2，约 32.1 MB）。  
   安装包仅包含程序源码、`omip.exe` 原生宿主、内置 `uv.exe` 与 `MuseScore_General.sf3` 音色库，不含 PyTorch / CUDA 与模型权重。
2. 双击运行安装向导（支持简体中文 / English / 繁體中文 / 日本語 / Русский 选择）：
   - 首次安装默认路径为 `%LOCALAPPDATA%\Programs\omip`（无需管理员权限，可自定义）；若本机已安装旧版或同版，向导自动带出原安装目录并执行无损覆盖。
   - 向导自动检测本机显卡与系统版本并预选 PyTorch 运行档位（可手动改选）：

     | 硬件与系统条件 | 自动匹配档位 | 说明 |
     | --- | --- | --- |
     | NVIDIA RTX 50 系（Blackwell） | `cu128` | PyTorch CUDA 12.8 |
     | NVIDIA GTX 10 / 16 系、RTX 20 ~ 40 系 | `cu124` | PyTorch CUDA 12.4 |
     | AMD RX 7000 / 9000、Radeon 880M/890M、AI Max（仅 Windows 11） | `rocm` (**实验性 Beta**) | AMD HIP / ROCm；失败自动降级 CPU |
     | Intel Arc 独显 / Core Ultra 核显 | `xpu` (**实验性 Beta**) | Intel PyTorch XPU；失败自动降级 CPU |
     | AMD RX 6000 及更早 / Win10 A 卡 / 老 Intel 核显 / 无独显 | `cpu` | 纯 CPU 通用运行，内置 Transkun 2.0 可用 |

   - 简体中文向导默认预选「国内加速镜像」（南京大学等 PyTorch 镜像优先，官方源兜底），其余语言默认预选「官方源」。
3. 点击「安装」后自动配置独立 Python 3.12 环境（无需预先安装 Python），结束前自动通过 `bootstrap\check_env.py` 校验依赖完整性。
4. 安装完成后在桌面与开始菜单创建 **omip**，并在开始菜单提供「**切换显卡或修复环境**」快捷入口；覆盖安装或软件内更新均不会清除任何用户数据。

### 启动自检与硬件兜底

- `omip.exe` 启动前静默核验 `.venv` 与依赖完整性并维护并发互斥锁，通过 Windows Job Object 托管独立 Python AI 后端子进程。
- `src/midi_ai/core/gpu.py` 在推理前实跑矩阵乘与 `torch.fft.rfft` / `stft` 算子探针；若遇到驱动兼容问题（包含实验性 `rocm`/`xpu` 环境）或显存不足，自动降切片或无感回退至 CPU，避免闪退。

---

## 模型与下载

打开顶部「**模型中心**」按需下载权重（支持自定义模型存放目录，下载后全程离线运行）；分离模型优先魔搭（ModelScope），开源钢琴模型优先国内 HF 镜像与官方源，大文件启用多线程 Range 并发下载与完整性校验。

### 钢琴与多乐器转写引擎

| 模型 | 等级 / 推荐显存 | 体积 | 协议 | 说明 |
| --- | --- | --- | --- | --- |
| **Ensemble Ultra** | S 旗舰 · 6G+ | 复用成员模型 | 组合引擎 | 四模型共识融合，兼顾多乐器织体与细节密度 |
| **Ensemble Pro** | S 旗舰 · 4G+ | 复用成员模型 | 组合引擎 | 串行融合 Transkun + Aria-AMT + ByteDance（含管弦乐 Aria 主导融合） |
| **MuScriptor Large (1.4B)** | S 旗舰 · 8G (实测峰值 ~3.5G) | ~5.6 GB (BF16 流式) | CC BY-NC 4.0（需 HF Token） | 48 层 1.4B 旗舰多乐器大模型，低显存流式加载防 `mmap` 崩溃 |
| **MuScriptor Medium (307M)** | S 旗舰 · 6G+ | ~1.2 GB | CC BY-NC 4.0（需 HF Token） | 均衡多乐器条件转写大模型，内置 4 步图文向导与 DPAPI 密钥加密 |
| **Aria-AMT** | A+ 次旗舰 · 4G+ | ~426 MB | Apache-2.0 | 双阈值弱音保护与动态游标防截断，适应真实录音与强弱大动态 |
| **Transkun 2.0** | A 专业 · 纯 CPU | ~54 MB | MIT | 随包内置秒级就绪，原生 float32 直喂，纯 CPU 即可高速转写 |
| **ByteDance High-Res** | B 标准 · 4G+ | ~165 MB | CC BY 4.0（代码 MIT） | 纯 PyTorch 内嵌 CRNN 高分辨率钢琴与 CC64 踏板模型 |
| **MuScriptor GGUF (Small/Med/Large)** | B / A+ / S · CPU~6G | ~200 MB–2.6 GB | CC BY-NC 4.0 | 可选 GGUF+Vulkan 量化权重（配合独立 sidecar 桥接运行） |

### 音源分离、去混响与辅助分析模型

| 模型 | 类别 / 等级 | 推荐显存 | 说明 |
| --- | --- | --- | --- |
| **BS-RoFormer HyperACE v2（两阶段 / 2 轨）** | 音源分离 · S 旗舰 | 6G+ | 日常默认主力，两阶段超净析出干琴音色（人声 11.39 / 伴奏 17.70 dB） |
| **BS-RoFormer Resurrection（两阶段 / 2 轨）** | 音源分离 · S 旗舰 | 6G+ | 厚和声、强压缩流行混音备选，保留清晰击键瞬态 |
| **BS-RoFormer Revive 2（2 轨）** | 音源分离 · S 旗舰 | 6G+ | 超低串音专精，极净人声/伴奏剥离 |
| **BS-RoFormer 6 轨 / ViperX 两阶段** | 音源分离 · S 旗舰 | 6G+ | 独立析出钢琴 / 吉他 / 人声 / 鼓组 / 贝斯 / 其他共 6 轨 |
| **BS-RoFormer 4 轨** | 音源分离 · A+ 次旗舰 | 6G+ | MUSDB18 高精度 4 轨模型（SDR 9.66 dB） |
| **Mel-Band RoFormer 去混响** | 预处理开关 · S 旗舰 | 6G+ | `anvuew` 18.81 dB 温和去混响，改善现场与大厅音符粘连 |
| **Demucs `htdemucs_ft` / `htdemucs`** | 音源分离 · B / C | 6G+ / 4G / CPU | 经典 4 轨与轻量 CPU 兜底方案 |
| **Beat This / BTC-ISMIR19 / RMVPE / ADTOF** | 辅助分析 · A / A+ | CPU / 通用 | 深度节拍拍号追踪、170 类和弦识别、人声基频与鼓组分析 |

---

## FFmpeg（按需安装）

因许可证原因，安装包**不捆绑 FFmpeg**。解码 MP3 / FLAC / M4A / OPUS 等非 WAV 音频推荐安装 LGPL 构建并加入 `PATH`：

```powershell
winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
```

未安装 FFmpeg 不会阻断软件启动或核心运行，仅部分非 WAV 格式编解码受限。

---

## 常见问题

**1. 为什么安装包只有约 32.1 MB，首次安装时还需要下载运行库？**  
不同品牌与代际显卡匹配的 PyTorch 构建差异较大（`cu128` / `cu124` / `rocm` / `xpu` / `cpu`），因此安装包仅打包源码、Tauri 宿主、音色库与 `uv.exe`，首次安装再按本机硬件拉取对应依赖。后续覆盖升级不会重复下载。

**2. AMD 或 Intel 显卡在实验中遇到问题怎么办？**  
`rocm` 与 `xpu` 目前处于 **实验性 Beta** 阶段（由于驱动版本与架构差异可能存在个别兼容性问题）。安装期若拉取或校验失败会自动回退至纯 CPU 版 PyTorch；如运行中想手动切换，打开开始菜单 `omip` 目录下的「**切换显卡或修复环境**」重新选择 `cpu` 即可。

**3. 如何无损升级或清理已下载模型？**  
在软件内打开右上角「设置与更新 -> 检查更新」即可执行 Ed25519 + SHA256 验签后的静默无损升级；所有模型权重均存放在可自定义的模型目录中，可在「模型中心」直接管理或删除。

---

## 开发者指南

### 本地开发环境与分层测试

```powershell
# 1. 准备 Python 3.12 环境与依赖校验
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe bootstrap\check_env.py

# 2. 构建前端产物（React 19 + TypeScript + Vite）
npm --prefix frontend install
npm --prefix frontend run typecheck
npm --prefix frontend run build

# 3. 检查前端 5 语言词条一致性与 Rust 单元测试
.venv\Scripts\python.exe tools\check_i18n.py
cargo test --manifest-path src-tauri\Cargo.toml

# 4. 运行核心与集成回归测试
.venv\Scripts\python.exe tools\run_all_tests.py
```

### 构建 5 语言 Windows 安装包与签名更新清单

需本机已配置 Inno Setup 6、Rust 工具链（MinGW target）、Node.js 与 `uv`：

```powershell
powershell -ExecutionPolicy Bypass -File build\build_installer.ps1
```

输出位于 `dist_installer\omip_Setup.exe`、`omip_Setup.exe.sha256` 与 `latest.json`。

---

## 目录结构

```text
main.py                    Python AI 后端入口（--server / 离线自检）
bootstrap/                 环境自检与多语言增量部署（check_env.py / setup.ps1）
build/                     Inno Setup 5 语言打包脚本（build_installer.ps1 / installer.iss / languages/）
frontend/                  Tauri 2 Web 工作台（React 19 + TypeScript + 5 语言 i18n）
src-tauri/                 Tauri 2 Rust 宿主（Win32 Job Object / 5 语言托盘弹窗 / 静默更新跳板）
src/midi_ai/
  config.py                模型清单 / 路径 / 设置与 Windows DPAPI 密钥存储
  core/                    分离 / 转写融合 / 音频体检 / ETA / 局部重扒 / 软波表 / 更新器
  server/                  FastAPI REST + Range 音频流 + WebSocket 首帧鉴权接口
  resources/               SVG 矢量标识 / MuseScore_General.sf3 / 许可声明
tools/                     run_all_tests.py 与 check_i18n.py 检查入口
tests/                     core / server / E2E / 安装与显卡匹配自动化回归套件
```

---

## 许可证

- 本项目自身原创源码与安装包：**omip 非商业使用许可协议（仅限非商业使用，禁止销售 / 售卖）**（见 [LICENSE](LICENSE)）
- 内置音色库 `MuseScore_General.sf3`：见 `src/midi_ai/resources/licenses/MuseScore_General_License.md`
- Aria-AMT 推理适配署名（Apache-2.0）：见 `src/midi_ai/resources/licenses/Aria_AMT_Apache2_Notice.md`
- 全部第三方依赖与模型权重许可清单：见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
