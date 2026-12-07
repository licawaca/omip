<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="src/midi_ai/resources/icons/omip_wordmark_dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="src/midi_ai/resources/icons/omip_wordmark_light.svg" />
  <img src="src/midi_ai/resources/icons/omip_wordmark_light.svg" width="210" alt="omip" />
</picture>

# omip

Windows デスクトップ向け 音声→MIDI 変換・音源分離・ピアノ採譜スタジオ

[简体中文](README.md) | [English](README.en.md) | [繁體中文](README.zh-TW.md) | **日本語** | [Русский](README.ru.md)

[![Windows](https://img.shields.io/badge/Platform-Windows%2010%2F11%20(64--bit)-0078D6?style=flat-square)](https://github.com/licawaca/omip/releases/latest)
[![UI](https://img.shields.io/badge/UI-Tauri%202%20%2B%20React%2019-24C8DB?style=flat-square)](https://v2.tauri.app/)
[![Backend](https://img.shields.io/badge/Backend-FastAPI%20%2B%20PyTorch-3776AB?style=flat-square)](https://www.python.org/)
[![Languages](https://img.shields.io/badge/Languages-5%20Locales-10B981?style=flat-square)](README.md)
[![Release](https://img.shields.io/github/v/release/licawaca/omip?style=flat-square&label=Release&color=blue)](https://github.com/licawaca/omip/releases/latest)
[![License](https://img.shields.io/badge/License-Non--Commercial-orange?style=flat-square)](LICENSE)

[インストーラーをダウンロード (v1.1.2)](https://github.com/licawaca/omip/releases/download/v1.1.2/omip_Setup.exe) · [Releases](https://github.com/licawaca/omip/releases/latest) · [v1.1.2 の更新内容](#v112-の更新内容) · [インストール](#インストール) · [モデル一覧](#モデル一覧) · [よくある質問](#よくある質問) · [開発者向け](#開発者向け) · [ライセンス](#ライセンス)

</div>

---

**omip** は Windows 10 / 11（64 bit）ローカル環境で動作する音声→MIDI 変換・音源分離・ピアノ採譜スタジオです。MP3 / WAV / FLAC / M4A / OGG などの音声ファイルを高精度に標準 MIDI・五線譜（MusicXML）へ変換し、独立したステム音声へと分離します（音声読み込み -> 1秒音響診断と最適プリセット提案 -> 原曲直変換または 2 段階超低クロストーク分離 -> マルチモデル融合採譜 & 部分再採譜 -> 同期五線譜 / ピアノロール再生 [CC64 サステインペダル対応] -> MIDI / MusicXML / ステム出力）。

> 本リポジトリにはソースコード・ベクター素材・内蔵 SoundFont のみが含まれます。**モデル重みファイル・PyTorch / CUDA ランタイム・FFmpeg は同梱されていません。**  
> インストーラーが環境に応じた依存パッケージを自動構成し、各モデルはアプリ内の「モデルセンター」からオンデマンドで取得してオフライン実行できます。

---

## v1.1.2 の更新内容

- **「アップデートを確認」が GitHub のレート制限で止まらない**：`api.github.com` の匿名クォータを使い切った場合（HTTP 403）、`releases/latest` のリダイレクトから最新タグを解決してリリースアセットの `latest.json` を直接取得し、プロキシミラーへのフォールバックも維持します。3 経路すべて失敗したときだけエラーを返します。
- **オフラインでも信頼できる結論**：最後に署名検証を通過したマニフェストを 7 日間キャッシュし、ネットワークが完全に使えない場合はそのキャッシュへフォールバックして「オフラインのマニフェスト」と明示します。`Failed to fetch` の一行だけで終わることはありません。
- **失敗理由をそのまま表示**：`UpdaterError` は 503 + 読みやすい detail（例：「HTTP 403（GitHub API の匿名クォータ枯渇 / レート制限）」）に変換し、未捕捉例外の 500 レスポンスにも CORS ヘッダーを付与します。フロントエンドはレスポンスを二重に読まず、ネットワーク層の例外を `Failed to fetch` に潰しません。
- **回帰テスト**：`tests/test_v1_updater.py` にクォータ枯渇時のフォールバック、キャッシュフォールバック、キャッシュ期限切れの拒否、診断文言のアサーションを追加。

## v1.1.1 の主な機能ハイライト

- **ピアノロールのズームスライダーと配色凡例**：
  - ツールバーに**横方向ズームスライダー**を追加。再生ヘッド（または表示中心）を基準に 1x〜最大倍率まで無段階で拡大でき、従来の Ctrl+ホイール拡大も併用できます。
  - **「凡例」ボタン**（ホバー／クリックで展開）を追加し、青色の確定音符、黄枠の低信頼音符、明るい黄色の部分再採譜で追加された音符、赤い破線の漏れ候補、赤枠のゴースト候補を一度に説明。ホバー時には音高・時間範囲・トラック名とトラック色も表示します。
- **トラック色の統一と旧プロジェクトの正規化**：既定のトラック色をグレー `#8e8e98` からブランドブルー `#5b9dff` に変更。旧プロジェクトやセッション読み込み時は過去のグレー指定を無視し、ロール全体が灰色に沈む問題を解消しました。
- **両手レンダーモードのリセット修正**：再レンダリング・部分再採譜・セッション復元時に `both` へ強制復帰。右手／左手のみで描画した状態が残り、新しい音符が片手しか鳴らない／欠落する問題を修正しました。
- **AI 音響診断 schema v5（伴奏入りを純ピアノと誤判定しない）**：
  - 代表区間を 3 × 8 秒から **5 × 5 秒（15% / 35% / 55% / 72% / 88%）** に変更し、前奏・後奏の短い独奏が中盤の伴奏を隠すのを防止。
  - **deep_sub_ratio（<80 Hz）**、**floor_ratio（P15/P90）**、**spectral_flatness_p90** を追加。「クリーンなピアノ独奏」は打鍵感・低域・残響・スペクトル平坦度がすべて条件を満たす場合のみとし、ベースやストリングスが入るピアノ曲は自動的に 2 段階分離へ回します。
- **Ensemble Ultra 4 モデルのゴースト二次除去**：2/4 の同票で `transkun` + `bytedance_hr` の物理オンセット対を持たない弱い組み合わせに、相対エネルギーと局所ハーモニック SNR の再検査を実施。3 票以上で確定した基音の 1 オクターブ上の弱い倍音ゴーストも除去します。
- **GGUF モデルカードの状態細分化**：GGUF の重みだけ取得済みで `omip-muscriptor-gguf.exe` が無い場合、「重み取得済み・実行ファイル無し」の警告バッジとインライン案内を表示（NVIDIA は PyTorch 版 MuScriptor Large / Medium をそのまま利用できます）。
- **プリセット選択メニューの整理**：6 つのワークフロープリセットにモデル凡例と同じカラードットを採用し、依存が揃っていない場合のみ `n/m` を表示します。

回帰テストとして、`hand_render_mode="right"` が残るセッション復元、旧 `#8e8e98` トラック色、4 モデルでの弱い単票ゴースト、伴奏入りが `solo_piano` にならないことを検証。`tools/check_i18n.py` は 5 言語 × 750 キーのプレースホルダー完全一致を報告します。

## v1.1.0 の主な機能ハイライト

- **5 言語フルスタック対応（簡体字中国語 / English / 繁体字中国語 / 日本語 / Русский）**：
  - Web ワークベンチ UI（5 言語 × 735 キー）、Windows インストーラー（OS 言語の自動選択・手動切替対応）、`setup.ps1` セットアップ出力、および Tauri トレイ/システムダイアログまで全領域をローカライズ。
  - 初回インストール時に選択した言語がアプリの初期設定に自動反映されます（日本語・英語・繁体字・ロシア語は公式ミラーをデフォルト選択）。
- **マルチ GPU 自動判定と CPU 安全フォールバック**：
  - **NVIDIA CUDA**（RTX 50 系 `cu128` / GTX 10・16 & RTX 20–40 系 `cu124`）、**AMD ROCm（実験的 Beta）**（Windows 11 環境の RX 7000 / 9000 / Radeon 880M・890M・AI Max）、**Intel XPU（実験的 Beta）**（Arc 独立 GPU / Core Ultra 内蔵 GPU）を自動識別。
  - **Windows 11 バージョンガード**（Win10 の AMD GPU は安全のため `cpu` を選択）と **導入時 CPU 自動フォールバック**（`rocm`/`xpu` の導入失敗時に中断せず CPU 版 PyTorch を再導入）を搭載。実行前にも行列積 / `rfft` / `stft` プローブを行い、不具合時は無音で CPU に切り替えます。
- **次世代 2 段階分離・デバブ・1.4B 採譜エンジン**：
  - **2 段階クリーン 6 ステム分離**：**BS-RoFormer HyperACE v2**（標準主力）、**BS-RoFormer Resurrection**（重厚なミックス向け）、**BS-RoFormer Revive 2**（超低ボーカル漏れ）、**ViperX 2-Stage** および **Mel-Band RoFormer 残響除去（De-Reverb）スイッチ**を追加。
  - **1.4B 大規模モデル低 VRAM 対応 & 融合拡張**：**Ensemble Ultra**（4 モデル融合）と **MuScriptor Large (1.4B)**（BF16 ストリーミング読み込みで `mmap` クラッシュを防ぎ約 3.5 GB VRAM ピークで 8 GB GPU に対応）を追加。**Ensemble Pro** を拡張し、**Beat This**（拍・拍子）、**BTC-ISMIR19**（170 コード認識）、**RMVPE**、**ADTOF** を統合。
  - **6 つのワンクリックプリセット + AI 音響診断 + 推定時間（ETA）表示**：読み込み後約 1 秒の診断により「ハードウェア適合 / 最高精度」プリセットと予想所要時間を提示。
- **同期五線譜ビュー & スマート部分再採譜**：
  - **最寄り赤ゾーン一括選択 & 部分再採譜**：再生カーソルに最も近い低信頼区間を自動選択し、最適なモデルを提案。修復後はタイムライン上部に**薄黄色の修復マーカー**が表示され、クリックで元に戻す / `Ctrl+Y` でやり直し・ホバーで追加音符をハイライト表示できます（設定で常時ハイライト可）。
  - **五線譜同期追従 & コンパクト単一行ツールバー**：再生位置に連動する五線譜表示、**MusicXML 楽譜出力**、61 鍵ゲーム適応、全工程 **CC64 サステインペダル**保持、2x オーバーサンプリング SoundFont 試聴、Space キー再生トグルに対応。
- **Tauri 2 軽量アーキテクチャ & 署名付きサイレント更新**：
  - 旧 PySide6 / Qt GUI を完全廃止し、**Tauri 2 (Rust) + React 19 + 独立 Python 3.12 FastAPI バックエンド**（Win32 Job Object による確実な VRAM 解放）へ移行。**Ed25519 署名 + SHA256 + PE ヘッダー三重検証**による無劣化サイレント更新に対応（`.venv` やモデル・設定をすべて保持）。

---

## インストール

1. [Releases](https://github.com/licawaca/omip/releases/latest) から **`omip_Setup.exe`**（v1.1.2、約 32.1 MB）をダウンロードします。
2. インストーラーを起動し、言語（简体中文 / English / 繁體中文 / 日本語 / Русский）を選択します（標準パス `%LOCALAPPDATA%\Programs\omip`、管理者権限不要・上書き更新対応）。

| ハードウェア / OS 条件 | 自動選択プロファイル | 備考 |
| --- | --- | --- |
| NVIDIA RTX 50 シリーズ (Blackwell) | `cu128` | PyTorch CUDA 12.8 |
| NVIDIA GTX 10/16, RTX 20–40 シリーズ | `cu124` | PyTorch CUDA 12.4 |
| AMD RX 7000 / 9000, Radeon 880M/890M, AI Max (Windows 11) | `rocm` (**実験的 Beta**) | 失敗時は自動で CPU にフォールバック |
| Intel Arc / Core Ultra GPU | `xpu` (**実験的 Beta**) | 失敗時は自動で CPU にフォールバック |
| 旧世代 AMD/Intel GPU・Win10 AMD・GPU なし | `cpu` | 内蔵 Transkun 2.0 が即利用可能 |

---

## モデル一覧

### ピアノ・マルチ楽器採譜エンジン

| モデル | ランク / 推奨 VRAM | 容量 | ライセンス | 特徴 |
| --- | --- | --- | --- | --- |
| **Ensemble Ultra** | S · 6G+ | 既存モデル共用 | 融合エンジン | 4 モデル合意融合による高密度採譜 |
| **Ensemble Pro** | S · 4G+ | 既存モデル共用 | 融合エンジン | Transkun + Aria-AMT + ByteDance 直列融合 |
| **MuScriptor Large (1.4B)** | S · 8G (実測ピーク ~3.5G) | ~5.6 GB | CC BY-NC 4.0 (要 HF Token) | 48 層 1.4B フラグシップモデル（BF16 ストリーミング読み込み） |
| **MuScriptor Medium (307M)** | S · 6G+ | ~1.2 GB | CC BY-NC 4.0 (要 HF Token) | 4 ステップ入力ウィザード & DPAPI 暗号化対応 |
| **Aria-AMT** | A+ · 4G+ | ~426 MB | Apache-2.0 | 二重しきい値弱音保護・動的カーソルによる音切れ防止 |
| **Transkun 2.0** | A · CPU | ~54 MB | MIT | パッケージ同梱・float32 直接入力・CPU でも高速 |
| **ByteDance High-Res** | B · 4G+ | ~165 MB | CC BY 4.0 (コード MIT) | 純 PyTorch 内蔵 CRNN ピアノ & ペダルモデル |
| **MuScriptor GGUF (Small/Med/Large)** | B / A+ / S · CPU–6G | ~200 MB–2.6 GB | CC BY-NC 4.0 | GGUF+Vulkan 量子化ウェイト（sidecar 経由） |

### 音源分離・残響除去・補助解析モデル

| モデル | 種別 / ランク | 推奨 VRAM | 特徴 |
| --- | --- | --- | --- |
| **BS-RoFormer HyperACE v2 / Resurrection / Revive 2** | 音源分離 · S | 6G+ | 2 段階ボーカル分離の主力・重厚ミックス・低クロストーク特化 |
| **BS-RoFormer 6-Stem / ViperX 2-Stage** | 音源分離 · S | 6G+ | ピアノ・ギター・ボーカル・ドラム・ベース・その他に分離 |
| **BS-RoFormer 4-Stem** | 音源分離 · A+ | 6G+ | 高精度 4 ステム分離 |
| **Mel-Band RoFormer De-Reverb** | 前処理 · S | 6G+ | ホール残響を抑える任意トグル（`anvuew` 18.81 dB） |
| **Demucs `htdemucs_ft` / `htdemucs`** | 音源分離 · B / C | 6G+ / 4G / CPU | 定番 4 ステムおよび軽量 CPU フォールバック |
| **Beat This / BTC-ISMIR19 / RMVPE / ADTOF** | 補助解析 · A / A+ | CPU / 汎用 | 拍・拍子追跡、170 コード分類、ボーカル F0、ドラム採譜 |

---

## FFmpeg（推奨）

ライセンス上の理由により FFmpeg は**同梱されていません**。MP3 / FLAC / M4A / OPUS 等を扱う場合は LGPL ビルドを導入してください。

```powershell
winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
```

---

## よくある質問

**1. インストーラーが約 32.1 MB なのに初回起動前に容量が必要なのはなぜですか？**  
GPU（`cu128` / `cu124` / `rocm` / `xpu` / `cpu`）ごとに最適な PyTorch ホイールが異なるため、初回セットアップ時に環境に合わせて一度だけ取得します。アップデート時は `.venv` を維持するため再ダウンロードされません。

**2. 実験的 Beta の ROCm / XPU が環境に合わない場合は？**  
導入に失敗した場合は自動で CPU 版 PyTorch に切り替わります。後から変更したい場合はスタートメニュー内の **「GPU 切替または環境修復」** からいつでも `cpu` へ変更できます。

---

## 開発者向け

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

## ライセンス

- アプリケーション本体およびインストーラー：**omip 非商用利用ライセンス（非商用限定・再販売禁止）**（[LICENSE](LICENSE)）
- 内蔵 SoundFont `MuseScore_General.sf3`：`src/midi_ai/resources/licenses/MuseScore_General_License.md`
- Aria-AMT 推論適応表記（Apache-2.0）：`src/midi_ai/resources/licenses/Aria_AMT_Apache2_Notice.md`
- サードパーティ依存パッケージおよびモデルライセンス一覧：[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
