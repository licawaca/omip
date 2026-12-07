# MuScriptor GGUF + Vulkan 原生 Sidecar 规范

本目录提供与 [DamRsn/muscriptor.cpp](https://github.com/audiohacking/muscriptor.cpp) 对接的独立进程协议与包装桥接脚本，完全免 PyTorch、免 CUDA Toolkit 依赖，可在 Windows 上通过 **Vulkan**（NVIDIA / AMD / Intel 核显通吃）或 CPU 本地运行。

## 二进制查找顺序

`omip` 通过 `find_muscriptor_gguf_binary()` 自动探测以下路径（无需重启，放下即生效）：
1. 环境变量 `OMIP_MUSCRIPTOR_GGUF_BIN`
2. `<程序目录>/bin/omip-muscriptor-gguf.exe`
3. `<用户数据目录>/bin/omip-muscriptor-gguf.exe`
4. `<程序目录>/bin/muscriptor.exe` 或系统 `PATH` 中的 `muscriptor-cli` / `muscriptor`

## CLI 调用参数

```text
omip-muscriptor-gguf.exe \
  --model <muscriptor-medium-f16.gguf> \
  --input <audio.wav> \
  --output <out.mid> \
  --device <vulkan|cpu|auto> \
  --format jsonl \
  [--instruments acoustic_piano,violin] \
  [--resume-from 42.5]
```

## stdout JSON Lines 流式协议

每行一条完整 UTF-8 JSON 对象：

- `{"type":"ready","backend":"vulkan","device":"Intel Iris Xe"}`
- `{"type":"progress","progress":0.42,"stage":"chunk 12/28","cursor_sec":60.0}`
- `{"type":"notes","track":"Acoustic Piano","program":0,"is_drum":false,"cursor_sec":60.0,"notes":[{"start":1.2,"end":1.65,"pitch":60,"velocity":84}]}`
- `{"type":"done","midi_path":"C:/.../out.mid"}`
- `{"type":"error","message":"..."}`

## 编译获取方式

- 本机已安装 CMake + Ninja + LunarG Vulkan SDK 时运行：`build/build_muscriptor_gguf.ps1`
- 或直接通过 GitHub Actions 工作流 `.github/workflows/build-muscriptor-gguf.yml` 云端编译 Windows Vulkan Release 包下载使用。
