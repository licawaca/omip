# MuseScore General SoundFont — 来源与许可说明

本软件随包分发的默认 MIDI 试听音色为 **MuseScore General**（`resources/fonts/MuseScore_General.sf3`）。

## 来源

- 上游：MuseScore 官方仓库 <https://github.com/musescore/MuseScore>
- 路径：`share/sound/FluidR3Mono_GM.sf3`
- 大小：23,712,790 字节
- Git blob SHA-1：`90710669bf3c87b1d5b5787ce2c269ea66ded877`
- 许可证原文：`share/sound/FluidR3Mono_License.md`（见同目录 `MuseScore_General_License.md`）

MuseScore 官方 `share/sound/README.md` 说明：仓库中提供的 `MuseScore_General` 占位文件
正是 `FluidR3Mono_GM.sf3` 的精确副本（MuseScore 2.1 起提供），用于在无法下载最新版
`MuseScore_General.sf3` 时保证开发时有声音。

## 许可

MIT（详见 `MuseScore_General_License.md` 全文，含完整版权与署名行）。
该文件明确要求：**The acknowledgements and copyright notices above must be included
in any derivative work.** 因此本目录随附未经改写的许可证原文。

## 加载性能提示

TinySoundFont 0.3.7 支持 SF3（Ogg Vorbis）格式。实测首次 `sfload()` 加载该 23.7 MB
音色约需 5 秒，本软件在 `core/playback.py` 中按 (路径, 采样率) 缓存 Synth，
避免每次预览重复加载。
