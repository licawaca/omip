<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="src/midi_ai/resources/icons/omip_wordmark_dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="src/midi_ai/resources/icons/omip_wordmark_light.svg" />
  <img src="src/midi_ai/resources/icons/omip_wordmark_light.svg" width="210" alt="omip" />
</picture>

# omip

Windows 桌面端音訊轉 MIDI、音源分離與鋼琴扒譜工作室（Audio to MIDI / Piano Transcription & Stem Separation）

[简体中文](README.md) | [English](README.en.md) | **繁體中文** | [日本語](README.ja.md) | [Русский](README.ru.md)

[![Windows](https://img.shields.io/badge/Platform-Windows%2010%2F11%20(64--bit)-0078D6?style=flat-square)](https://github.com/licawaca/omip/releases/latest)
[![UI](https://img.shields.io/badge/UI-Tauri%202%20%2B%20React%2019-24C8DB?style=flat-square)](https://v2.tauri.app/)
[![Backend](https://img.shields.io/badge/Backend-FastAPI%20%2B%20PyTorch-3776AB?style=flat-square)](https://www.python.org/)
[![Languages](https://img.shields.io/badge/Languages-5%20Locales-10B981?style=flat-square)](README.md)
[![Release](https://img.shields.io/github/v/release/licawaca/omip?style=flat-square&label=Release&color=blue)](https://github.com/licawaca/omip/releases/latest)
[![License](https://img.shields.io/badge/License-Non--Commercial-orange?style=flat-square)](LICENSE)

[下載安裝包 (v1.1.2)](https://github.com/licawaca/omip/releases/download/v1.1.2/omip_Setup.exe) · [Releases](https://github.com/licawaca/omip/releases/latest) · [v1.1.2 更新內容](#v112-更新內容) · [安裝與使用](#安裝與使用) · [模型與下載](#模型與下載) · [常見問題](#常見問題) · [開發者指南](#開發者指南) · [授權條款](#授權條款)

</div>

---

**omip** 是一款運行於 Windows 10 / 11（64 位元）本機的音訊轉 MIDI 與音源分離桌面工作室，支援將 MP3 / WAV / FLAC / M4A / OGG 等常見音訊高品質轉寫為標準 MIDI 與五線譜（MusicXML），並拆分為獨立分軌音訊：匯入音訊 -> AI 聲學體檢與一鍵推薦 -> 原曲直轉或兩階段超淨分軌 -> 多模型融合扒譜與智慧局部重扒 -> 同步五線譜 / 鋼琴捲簾預覽（含 CC64 延音踏板） -> 匯出標準 MIDI / MusicXML / 多格式分軌。

> 倉庫僅包含原始碼、向量圖示與內建軟波表音色庫，**不包含模型權重、PyTorch / CUDA 執行庫與 FFmpeg**。  
> 安裝精靈會依本機顯示卡自動設定對應依賴；模型權重可於軟體「模型中心」按需下載並離線執行。

---

## v1.1.2 更新內容

- **「檢查更新」不再被 GitHub 限流卡死**：當 `api.github.com` 匿名配額用盡（HTTP 403）時，自動改用 `releases/latest` 跳轉解析最新標籤、直取發佈資產中的 `latest.json`，並保留代理鏡像回退；三條路徑全部失敗才報錯，不再讓 60 次/小時的匿名額度決定軟體能否更新。
- **離線也有可信結論**：最近一次驗簽通過的清單會快取 7 天，網路完全不可用時回退該快取，並在介面上明確標註「離線清單」，不再只顯示一句 `Failed to fetch`。
- **失敗原因直給使用者**：後端 `UpdaterError` 統一轉為 503 + 可讀 detail（例如「HTTP 403（GitHub API 匿名配額用盡 / 觸發限流）」），未捕獲異常返回的 500 回應補齊 CORS 標頭，前端也不再重複讀取回應內容、不再把網路層異常吞成 `Failed to fetch`。
- **回歸測試**：`tests/test_v1_updater.py` 新增配額耗盡回退、快取回退、快取過期攔截與診斷文案斷言。

## v1.1.1 版本亮點回顧

- **鋼琴捲簾縮放滑軌與顏色圖例**：
  - 工具列新增**橫向縮放滑軌**，以播放頭（或視窗中心）為錨點無段放大 1x → 最大倍率，拖動即縮放，原有 Ctrl+滾輪高倍縮放同樣保留；
  - 新增**「圖例」按鈕**（懸停或點擊展開），一次說明捲簾配色：藍色正常音符、黃框存疑音、亮黃重扒新增音、紅色虛線疑似漏音、紅框高危鬼音，並強化滑鼠懸停提示（音高／時間區間／所屬軌與軌色）。
- **軌色統一與歷史工程歸一化**：預設軌色由灰 `#8e8e98` 改為品牌藍 `#5b9dff`，載入舊工程與工作階段時自動忽略歷史灰色軌色，避免整條捲簾連同音符一起發灰難辨。
- **雙手渲染模式復位修正**：重新渲染、局部重扒與工作階段還原時強制回到 `both`，修復「上次切換過單右手／單左手後，重扒後的新音符仍只渲染單手，導致左手聲部遺失或新音符聽不到」。
- **AI 聲學健檢 schema v5（伴奏混音不再誤判純鋼琴）**：
  - 代表視窗由 3 段 8 秒改為 **5 段 5 秒（15% / 35% / 55% / 72% / 88%）**，避免前奏與尾奏的短時獨奏掩蓋中段伴奏；
  - 新增 **deep_sub_ratio（<80 Hz）**、**floor_ratio（P15/P90 電平底比）** 與 **spectral_flatness_p90** 三項特徵，「純鋼琴獨奏」改為多項聯合判定，帶貝斯鋪底／弦樂墊的鋼琴曲會自動改走兩階段分軌。
- **Ensemble Ultra 四模型鬼音二次淨化**：對僅 2/4 平票且不含 `transkun` + `bytedance_hr` 雙物理起音核心的弱組合，追加相對能量＋局部諧波 SNR 聲學複核，並過濾已由 ≥3 票確認的基音上方一個八度的弱泛音鬼影。
- **模型中心 GGUF 狀態細分**：GGUF 權重已下載但缺少 `omip-muscriptor-gguf.exe` 時，模型卡顯示「權重已下 · 缺運行程序」黃色徽章與行內提示（N 卡可直接改用 PyTorch 版 MuScriptor Large / Medium）。
- **場景預設選擇器視覺收斂**：6 套工作流預設下拉改用與模型圖例一致的圓點色標，僅在相依項目未全部就緒時顯示 `n/m` 計數。

回歸覆蓋：磁碟工作階段殘留 `hand_render_mode="right"` 的還原復位、歷史 `#8e8e98` 灰軌色歸一化、四模型弱單票鬼音攔截、帶伴奏混音不判 `solo_piano`；`tools/check_i18n.py` 回報五語言 750 詞條佔位符 100% 對齊。

## v1.1.0 版本亮點回顧

- **5 語言全端原生支援（簡中 / English / 繁體中文 / 日本語 / Русский）**：
  - 軟體 Web 工作台（5 語言 × 735 詞條）、Windows 安裝精靈（依系統語言自動預選並支援切換）、`setup.ps1` 部署腳本與 Tauri 系統匣/原生效應對話框全面在地化；
  - 首次互動安裝完成後會自動將安裝精靈所選語言寫入初始設定；繁體中文、英文、日文、俄文預設優先官方下載源（簡體中文預設國內鏡像）。
- **多品牌顯示卡自動匹配與安全保底**：
  - 自動識別 **NVIDIA CUDA**（RTX 50 系列 `cu128`、GTX 10/16 與 RTX 20–40 系列 `cu124`）、**AMD ROCm（實驗性 Beta）**（Windows 11 下的 RX 7000 / 9000 / Radeon 880M / 890M / AI Max）以及 **Intel XPU（實驗性 Beta）**（Arc 獨顯 / Core Ultra 內顯）；
  - 具備 **Windows 11 版本防護**（Win10 下的 AMD 新卡自動安全歸入 `cpu`）與 **安裝階段自動降級保底**（`rocm`/`xpu` 安裝失敗時自動重裝純 CPU 版 PyTorch）；執行期啟動前實跑矩陣乘 / `rfft` / `stft` 算子探針，異常時無感退回 CPU。
- **新一代兩階段超淨分軌、去混響與 1.4B 大模型轉寫**：
  - **兩階段超淨 6 軌分離**：新增 **BS-RoFormer HyperACE v2**（日常預設主力）、**BS-RoFormer Resurrection**（厚重混音備選）、**BS-RoFormer Revive 2**（超低人聲串音）與 **ViperX 兩階段 6 軌**，並提供 **Mel-Band RoFormer 獨立去混響開關**；
  - **多引擎轉寫與 1.4B 旗艦模型低顯存適配**：新增 **Ensemble Ultra**（四模型融合）與 **MuScriptor Large (1.4B)**（採用 BF16 純串流載入避免大檔 `mmap` 崩潰，峰值顯存約 3.5 GB 適配 8 GB 顯示卡）；升級 **Ensemble Pro**（加入管弦樂/多樂器 Aria 主導融合）；整合 **Beat This**（節拍/強拍/拍號）、**BTC-ISMIR19**（170 類大和弦詞表）、**RMVPE** 與 **ADTOF**；
  - **6 套一鍵場景預設 + AI 智慧診斷 + 校準耗時預估（ETA）**：匯入音訊後約 1 秒完成聲學體檢，結合本機硬體提供「硬體適配 / 最高精度」雙推薦與耗時預估。
- **同步五線譜與智慧局部重扒工作台**：
  - **一鍵選最近紅區 + 局部重扒**：自動定位離播放進度線最近的存疑紅區並推薦合適模型重扒；完成後時間軸上方顯示**淡黃色修復標記**，點擊即可一鍵復原、`Ctrl+Y` 重做，滑鼠懸停即高亮新音符（設定內可開啟常亮顯示）；
  - **同步五線譜視圖與單排緊湊工具列**：五線譜隨播放進度同步走帶，支援 **MusicXML 樂譜匯出**、61 鍵遊戲適配、全鏈路 **CC64 延音踏板**保留、2x 過採樣軟波表純淨試聽與空白鍵智慧播放控制。
- **Tauri 2 輕量化桌面架構與簽章無損更新**：
  - 全面移除舊版 PySide6/Qt GUI，採用 **Tauri 2（Rust）+ React 19 + 獨立 Python 3.12 FastAPI 後端**（Windows Job Object 託管釋放顯存），內建 **Ed25519 + SHA256 + PE 三重校驗**靜默無損更新（100% 保留 `.venv`、模型權重、設定與工程資料）。

---

## 安裝與使用

1. 前往 [Releases](https://github.com/licawaca/omip/releases/latest) 下載 **`omip_Setup.exe`**（v1.1.2，約 32.1 MB）。
2. 執行安裝精靈（可選 简体中文 / English / 繁體中文 / 日本語 / Русский）：
   - 首次預設安裝於 `%LOCALAPPDATA%\Programs\omip`（免系統管理員權限）；舊版或同版重裝將自動讀取登錄檔路徑進行無損覆蓋。
   - 依系統版本與顯示卡自動預選檔位：

     | 硬體與系統條件 | 自動匹配檔位 | 說明 |
     | --- | --- | --- |
     | NVIDIA RTX 50 系列（Blackwell） | `cu128` | PyTorch CUDA 12.8 |
     | NVIDIA GTX 10/16、RTX 20–40 系列 | `cu124` | PyTorch CUDA 12.4 |
     | AMD RX 7000 / 9000、Radeon 880M/890M、AI Max（僅 Windows 11） | `rocm` (**實驗性 Beta**) | 失敗自動降級 CPU |
     | Intel Arc 獨顯 / Core Ultra 內顯 | `xpu` (**實驗性 Beta**) | 失敗自動降級 CPU |
     | 舊款 AMD/Intel 顯示卡 / Win10 A 卡 / 無獨顯 | `cpu` | 純 CPU 通用執行，內建 Transkun 2.0 可用 |

3. 點擊「安裝」後透過隨附 `uv.exe` 建立獨立 Python 3.12 `.venv`，完成前由 `bootstrap\check_env.py` 驗證全部依賴。開始功能表亦提供「**切換顯示卡或修復環境**」入口。

---

## 模型與下載

於軟體頂部「**模型中心**」按需下載（支援自訂目錄，下載後可完全離線執行）：

### 鋼琴與多樂器轉寫引擎

| 模型 | 等級 / 推薦顯存 | 體積 | 授權 | 說明 |
| --- | --- | --- | --- | --- |
| **Ensemble Ultra** | S 旗艦 · 6G+ | 共用成員模型 | 組合引擎 | 四模型共識融合，兼顧多樂器織體與細節 |
| **Ensemble Pro** | S 旗艦 · 4G+ | 共用成員模型 | 組合引擎 | 串流融合 Transkun + Aria-AMT + ByteDance |
| **MuScriptor Large (1.4B)** | S 旗艦 · 8G (~3.5G 峰值) | ~5.6 GB | CC BY-NC 4.0（需 HF Token） | 48 層 1.4B 旗艦模型，BF16 串流載入適配 8G 顯卡 |
| **MuScriptor Medium (307M)** | S 旗艦 · 6G+ | ~1.2 GB | CC BY-NC 4.0（需 HF Token） | 內建 4 步 HF Token 精靈與 DPAPI 加密儲存 |
| **Aria-AMT** | A+ 次旗艦 · 4G+ | ~426 MB | Apache-2.0 | 雙閾值弱音保護與動態游標防截斷 |
| **Transkun 2.0** | A 專業 · 純 CPU | ~54 MB | MIT | 隨包內建秒級就緒，原生 float32 直餵 |
| **ByteDance High-Res** | B 標準 · 4G+ | ~165 MB | CC BY 4.0（程式 MIT） | 純 PyTorch 內嵌 CRNN 鋼琴與踏板模型 |
| **MuScriptor GGUF (Small/Med/Large)** | B / A+ / S · CPU~6G | ~200 MB–2.6 GB | CC BY-NC 4.0 | 可選 GGUF+Vulkan 量化權重（搭配獨立 sidecar） |

### 音源分離、去混響與輔助分析

| 模型 | 類別 / 等級 | 推薦顯存 | 說明 |
| --- | --- | --- | --- |
| **BS-RoFormer HyperACE v2 / Resurrection / Revive 2** | 音源分離 · S 旗艦 | 6G+ | 兩階段超淨去人聲與伴奏分離主力/進階模型 |
| **BS-RoFormer 6 軌 / ViperX 兩階段** | 音源分離 · S 旗艦 | 6G+ | 拆出鋼琴 / 吉他 / 人聲 / 鼓組 / 貝斯 / 其他 6 軌 |
| **BS-RoFormer 4 軌** | 音源分離 · A+ 次旗艦 | 6G+ | MUSDB18 高精度 4 軌分離 |
| **Mel-Band RoFormer 去混響** | 前處理開關 · S 旗艦 | 6G+ | 獨立去混響開關，改善廳堂/現場音符黏連 |
| **Demucs `htdemucs_ft` / `htdemucs`** | 音源分離 · B / C | 6G+ / 4G / CPU | 經典 4 軌與輕量 CPU 備案 |
| **Beat This / BTC-ISMIR19 / RMVPE / ADTOF** | 輔助分析 · A / A+ | CPU / 通用 | 節拍拍號追蹤、170 類和弦辨識、人聲基頻與鼓組轉寫 |

---

## FFmpeg（按需安裝）

因授權因素安裝包**不綁定 FFmpeg**。解碼 MP3 / FLAC / M4A / OPUS 等格式建議安裝 LGPL 版本並加入 `PATH`：

```powershell
winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
```

---

## 常見問題

**1. 為什麼安裝包僅約 32.1 MB，首次安裝卻需要下載數 GB 執行庫？**  
各品牌顯示卡對應不同的 PyTorch 建置版本（`cu128` / `cu124` / `rocm` / `xpu` / `cpu`），因此僅於首次安裝時依本機硬體拉取對應執行庫；日後覆蓋更新不會重複下載。

**2. 實驗性 AMD ROCm 或 Intel XPU 若發生問題怎麼處理？**  
安裝階段若失敗會自動重裝純 CPU 版 PyTorch 保底；您亦可隨時從開始功能表 `omip` 目錄執行「**切換顯示卡或修復環境**」手動改為 `cpu`。

---

## 開發者指南

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe bootstrap\check_env.py
npm --prefix frontend install && npm --prefix frontend run typecheck && npm --prefix frontend run build
.venv\Scripts\python.exe tools\check_i18n.py
cargo test --manifest-path src-tauri\Cargo.toml
.venv\Scripts\python.exe tools\run_all_tests.py
powershell -ExecutionPolicy Bypass -File build\build_installer.ps1
```

---

## 授權條款

- 本專案原始碼與安裝包：**omip 非商業使用授權協議（僅限非商業使用，禁止銷售 / 販售）**（見 [LICENSE](LICENSE)）
- 內建音色庫 `MuseScore_General.sf3`：`src/midi_ai/resources/licenses/MuseScore_General_License.md`
- Aria-AMT 推論適配署名（Apache-2.0）：`src/midi_ai/resources/licenses/Aria_AMT_Apache2_Notice.md`
- 全部第三方依賴與模型權重授權清單：見 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
