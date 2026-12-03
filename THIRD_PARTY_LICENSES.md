# 第三方组件许可清单（THIRD_PARTY_LICENSES）

本文件列出 **omip** 运行所需的第三方组件及其许可证，供合规审查与随包分发使用。
完整许可证文本位于对应 Python 包的 `*.dist-info/licenses/`、`LICENSE`、`COPYING` 文件中；
随包内置资产的许可见 `src/midi_ai/resources/licenses/`。

- 本项目自身代码与安装包：omip 非商业使用许可协议（仅限非商业使用，禁止销售 / 售卖，见仓库根目录 `LICENSE`）。
- 本安装包不捆绑 FFmpeg、不捆绑任何模型权重。

---

## 1. 随包内置资产

| 资产 | 位置 | 许可证 |
| --- | --- | --- |
| MuseScore_General.sf3 | `src/midi_ai/resources/fonts/` | MIT（FluidR3 音色库衍生，含完整署名），文本见 `resources/licenses/MuseScore_General_License.md` |
| 应用图标与矢量标识 | `src/midi_ai/resources/icons/app_icon.ico`、`omip_wordmark_*.svg` | 项目自有（见 `resources/licenses/`） |

## 2. 桌面宿主与前端框架（Tauri 2 + React + OJO Design）

| 组件 | 版本 | 许可证 |
| --- | --- | --- |
| Tauri 2（`tauri` / `tauri-plugin-dialog`） | 2.x | Apache-2.0 OR MIT |
| React / ReactDOM / Vite / Tailwind CSS / lucide-react | 19.x / 6.x / 3.x / 0.475+ | MIT / ISC |
| uiverse-io/galaxy（精选 UI 组件原型） | — | MIT（前端组件经 Token 化清洗复用，保留于 `frontend/src/components/ui/` 并署名） |

> 自 v1.0.0 起，旧版 PySide6 / Qt GUI 依赖已全面退场；前端桌面宿主采用系统内置 Microsoft Edge WebView2 运行时。

## 3. 运行时 Python 依赖（按许可证归类）

下表为 `bootstrap/check_env.py` 要求安装 / 校验的核心依赖。

### BSD / BSD-3-Clause / BSD-2-Clause

| 组件 | 版本 |
| --- | --- |
| torch / torchaudio | 由所选档位决定（cu128：2.7.0+cu128；cu124：2.6.0；cpu：对应 CPU wheel） |
| numpy | 2.5.4 |
| scipy | 1.18.1 |
| pillow | 13.0.0 |
| soundfile | 0.14.0 |
| cloudpickle | 3.1.2 |
| colorama | 0.4.6 |
| decorator | 5.3.1 |
| httpcore2 / httpx2 | 2.16.0 |
| Jinja2 | 3.1.6 |
| mpmath | 1.3.0 |
| numba / llvmlite | 0.68.1 / 0.50.0 |
| protobuf | 7.36.2 |
| scikit-learn | 1.9.1 |
| sympy | 1.14.0 |

### MIT

| 组件 | 版本 |
| --- | --- |
| transkun | 2.0.1 |
| mt3-infer | 0.2.0 |
| demucs | 4.1.0 |
| basic-pitch | 0.4.0 |
| mido | 1.3.3 |
| pretty_midi | 0.2.11.post0 |
| tinysoundfont | 0.3.7 |
| fastapi / starlette / pydantic | >=0.115 |
| uvicorn / websockets | >=0.30 |
| rotary-embedding-torch | >=0.8 |
| BS-RoFormer（代码） | 内嵌适配（MIT） |
| ByteDance High-Res Piano（代码） | 内嵌适配（MIT） |
| einops | 0.8.2 |
| julius | 0.2.8 |
| moduleconf | 0.1.4 |
| mir_eval | 0.8.2 |
| pydub | 0.25.1 |
| PyAudio | 0.2.14 |
| pytorch-ranger | 0.1.1 |
| charset-normalizer | 3.5.2 |
| h11 | 0.16.0 |
| markdown-it-py | 4.2.0 |
| mdurl | 0.1.2 |
| rich | 15.0.0 |
| six | 1.17.0 |
| onnxruntime(-gpu) | 1.31.1（GPU 档安装 onnxruntime-gpu） |

### Apache-2.0

| 组件 | 版本 |
| --- | --- |
| transformers | 4.56.2 |
| tokenizers | 0.22.2 |
| huggingface_hub | 0.36.2 |
| safetensors | 0.8.0 |
| requests | 2.34.2 |
| absl-py | 2.5.1 |
| flatbuffers | 25.12.19 |
| hf-xet | 1.8.0 |
| torch-optimizer | 0.3.0 |

### ISC

| 组件 | 版本 |
| --- | --- |
| librosa | 1.0.0 |
| resampy | 0.4.2 |
| shellingham | 1.5.4 |

### MPL-2.0

| 组件 | 版本 |
| --- | --- |
| certifi | 2026.10.23 |
| tqdm | 4.70.1（MPL-2.0 AND MIT 双许可） |

### 其它

| 组件 | 版本 | 说明 |
| --- | --- | --- |
| setuptools | 80.9.0 | MIT / BSD（PSF 系） |
| packaging | 26.3 | Apache-2.0 / BSD-2-Clause 双许可 |
| urllib3 | 2.8.0 | MIT（部分文件 Apache-2.0） |
| soxr | 1.1.0 | LGPL-2.1（libsoxr）/ BSD（PFFFT），仅以 wheel 链接形式依赖 |
| lameenc | 1.9.0 | LGPL（LAME 编码封装） |
| PyYAML | 6.0.3 | MIT |
| cryptography | >=42.0 | Apache-2.0 OR BSD-3-Clause |
| pycparser / cffi | 3.12 / 2.1.1 | BSD / MIT |

> 上述为常见传递依赖中需要关注的条目；安装环境内每个包自带的 `licenses/` 与
> `METADATA` 才是权威文本，冲突时以后者为准。

## 4. 外部程序（不随包分发）

| 组件 | 用途 | 许可证 |
| --- | --- | --- |
| FFmpeg | 音频 / 视频解码 | 需用户自行安装（建议 LGPL 构建）：`winget install --id Gyan.FFmpeg -e` |

## 5. 模型权重（用户自行下载，不随包分发）

| 模型 | 上游许可证 | 说明 |
| --- | --- | --- |
| Transkun 2.0 | MIT（见上游仓库） | 首次使用在「模型」页初始化/下载 |
| Aria-AMT（EleutherAI `piano-medium-double-1.0`） | Apache-2.0（内嵌推理适配署名见 `resources/licenses/Aria_AMT_Apache2_Notice.md`） | 首次使用在「模型」页下载 |
| ByteDance High-Res Piano（权重 `CRNN_note_F1=0.9677_pedal_F1=0.9186.pth`） | **CC BY 4.0**（代码 MIT，权重作者 Qiuqiang Kong et al.） | 随界面与许可清单如实署名作者（Qiuqiang Kong et al.） |
| BS-RoFormer-SW 6 轨 & BS-RoFormer 4 轨 | 代码 **MIT** / 社区权重以源仓库声明为准 | `BS-Rofo-SW-Fixed`（enerjazzer/ZFTurbo 社区）；`ep_17_sdr_9.6568`（ZFTurbo） |
| Demucs htdemucs / htdemucs_ft | MIT | 经典与轻量分离兜底 |
| MuScriptor Medium（Kyutai & Mirelo） | **CC BY-NC 4.0**（仅限非商用，HF 受限仓库） | 须由用户自行在 Hugging Face 同意协议并配置个人 Read Token 后下载 |

## 6. 合规提示

1. 分发二进制安装包时，请同时分发本文件、`LICENSE` 以及 `src/midi_ai/resources/licenses/` 下的音色库许可。
2. PySide6 的 LGPLv3 要求保留许可证声明与版权信息，并保证用户可以替换该库
   （动态链接满足此要求）。
3. FFmpeg 若采用 GPL 构建会引入额外义务；本安装包默认引导用户使用 LGPL 构建。
