<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="src/midi_ai/resources/icons/omip_wordmark_dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="src/midi_ai/resources/icons/omip_wordmark_light.svg" />
  <img src="src/midi_ai/resources/icons/omip_wordmark_light.svg" width="210" alt="omip" />
</picture>

# omip

Локальная настольная студия для Windows: преобразование аудио в MIDI, разделение стемов и транскрипция фортепиано

[简体中文](README.md) | [English](README.en.md) | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md) | **Русский**

[![Windows](https://img.shields.io/badge/Platform-Windows%2010%2F11%20(64--bit)-0078D6?style=flat-square)](https://github.com/licawaca/omip/releases/latest)
[![UI](https://img.shields.io/badge/UI-Tauri%202%20%2B%20React%2019-24C8DB?style=flat-square)](https://v2.tauri.app/)
[![Backend](https://img.shields.io/badge/Backend-FastAPI%20%2B%20PyTorch-3776AB?style=flat-square)](https://www.python.org/)
[![Languages](https://img.shields.io/badge/Languages-5%20Locales-10B981?style=flat-square)](README.md)
[![Release](https://img.shields.io/github/v/release/licawaca/omip?style=flat-square&label=Release&color=blue)](https://github.com/licawaca/omip/releases/latest)
[![License](https://img.shields.io/badge/License-Non--Commercial-orange?style=flat-square)](LICENSE)

[Скачать установщик (v1.1.0)](https://github.com/licawaca/omip/releases/download/v1.1.0/omip_Setup.exe) · [Releases](https://github.com/licawaca/omip/releases/latest) · [Новое в v1.1.0](#новое-в-v110) · [Установка](#установка) · [Модели](#модели) · [Частые вопросы](#частые-вопросы) · [Разработчикам](#разработчикам) · [Лицензия](#лицензия)

</div>

---

**omip** — локальная рабочая станция для Windows 10 / 11 (64-bit) для транскрипции аудио в MIDI и разделения музыкальных дорожек. Поддерживает форматы MP3 / WAV / FLAC / M4A / OGG и преобразует их в стандартный MIDI и партитуры MusicXML, а также изолированные аудио-стемы: импорт -> акустическая диагностика за ~1 с и выбор пресета -> прямая транскрипция или двухэтапное разделение -> мультимодельный консенсус и локальное перераспознавание фрагментов -> синхронный нотный стан и пианоролл (с полной поддержкой педали CC64) -> экспорт MIDI / MusicXML / стемов.

> Репозиторий содержит только исходный код, векторную графику и встроенный SoundFont. **Веса моделей, PyTorch / CUDA и FFmpeg не включены в установщик.**  
> Мастер установки автоматически настраивает зависимости под вашу видеокарту, а модели загружаются по требованию внутри программы.

---

## Новое в v1.1.0

- **Полная поддержка 5 языков (简体中文 / English / 繁體中文 / 日本語 / Русский)**：
  - Локализованы веб-интерфейс (735 строк в каждом языке), мастер установки Windows (автоопределение языка ОС и ручной выбор), сценарий развертывания `setup.ps1`, а также системный трей и диалоги Tauri.
  - При первой установке выбранный в мастере язык автоматически сохраняется в начальные настройки программы (для русского, английского, традиционного китайского и японского по умолчанию выбираются официальные зеркала).
- **Автоподбор видеокарт разных производителей и надежный откат на CPU**：
  - Автоматически определяет **NVIDIA CUDA** (`cu128` для RTX 50 Blackwell, `cu124` для GTX 10/16 и RTX 20–40), **AMD ROCm (Experimental Beta)** (RX 7000 / 9000 / Radeon 880M / 890M / AI Max в Windows 11) и **Intel XPU (Experimental Beta)** (Arc и Core Ultra).
  - Добавлена **проверка Windows 11** (карты AMD на Win10 безопасно переводятся на `cpu`) и **автоматический откат на CPU при установке** (если экспериментальный профиль `rocm` или `xpu` не установится, `setup.ps1` автоматически установит CPU-версию PyTorch). Перед запуском выполняются пробы matmul / `rfft` / `stft` с тихим переключением на CPU при сбоях драйвера.
- **Двухэтапное разделение, де-реверберация и поддержка 1.4B модели**：
  - **Двухэтапное 6-стемовое разделение**: добавлены **BS-RoFormer HyperACE v2** (основной профиль), **BS-RoFormer Resurrection** (сложные плотные миксы), **BS-RoFormer Revive 2** (минимальное просачивание вокала), **ViperX 2-Stage**, а также отдельный переключатель подавления реверберации **Mel-Band RoFormer De-Reverb**.
  - **Расширенная матрица транскрипции**: добавлены **Ensemble Ultra** (4-модельный ансамбль) и **MuScriptor Large (1.4B)** (потоковый загрузчик BF16 с пиком ~3.5 ГБ VRAM без сбоев `mmap` на картах с 8 ГБ VRAM), обновлен **Ensemble Pro**, интегрированы **Beat This** (доли и размер), **BTC-ISMIR19** (170 аккордов), **RMVPE** и **ADTOF**.
  - **6 пресетов в один клик + AI-советник + калиброванная оценка времени (ETA)**: быстрая диагностика трека (~1 с) предлагает оптимальный и максимальный пресеты с прогнозом длительности.
- **Синхронный нотный стан и умная локальная доработка**：
  - **Выбор ближайшей красной зоны в один клик**: автоматически выделяет ближайший к курсору сомнительный участок и рекомендует подходящую модель для перераспознавания. Исправленные участки отмечаются **светло-желтой полосой** на шкале времени: клик по полосе отменяет правку, `Ctrl+Y` возвращает, наведение подсвечивает добавленные ноты (в настройках можно включить постоянную подсветку).
  - **Синхронный нотный стан и компактная панель инструментов**: живая прокрутка нотоносца при воспроизведении, экспорт **MusicXML**, режим 61 клавиши, сквозное сохранение педали **CC64**, SoundFont-синтезатор с 2x передискретизацией и управление пробелом.
- **Архитектура Tauri 2 и безопасные тихие обновления**：
  - Полный отказ от устаревшего PySide6/Qt GUI; стек **Tauri 2 (Rust) + React 19 + изолированный Python 3.12 FastAPI** под управлением Win32 Job Object для мгновенной очистки VRAM.
  - Встроенный механизм обновления проверяет подпись **Ed25519 + SHA256 + заголовок PE** и обновляет приложение без потери `.venv`, моделей и настроек.

---

## Установка

1. Скачайте **`omip_Setup.exe`** (`v1.1.0`, ~32.1 МБ) со страницы [Releases](https://github.com/licawaca/omip/releases/latest).
2. Запустите установщик и выберите нужный язык (简体中文 / English / 繁體中文 / 日本語 / Русский). Путь по умолчанию: `%LOCALAPPDATA%\Programs\omip` (права администратора не требуются; повторная установка выполняется поверх с сохранением всех данных).

| Оборудование и ОС | Профиль по умолчанию | Примечание |
| --- | --- | --- |
| NVIDIA RTX 50 (Blackwell) | `cu128` | PyTorch CUDA 12.8 |
| NVIDIA GTX 10/16, RTX 20–40 | `cu124` | PyTorch CUDA 12.4 |
| AMD RX 7000 / 9000, Radeon 880M/890M, AI Max (только Win11) | `rocm` (**Experimental Beta**) | При ошибке автооткат на CPU |
| Intel Arc / встроенная Core Ultra | `xpu` (**Experimental Beta**) | При ошибке автооткат на CPU |
| Старые AMD/Intel GPU, Win10 AMD или без дискретной GPU | `cpu` | Встроенная Transkun 2.0 готова сразу |

---

## Модели

### Транскрипция фортепиано и инструментов

| Модель | Уровень / VRAM | Размер | Лицензия | Описание |
| --- | --- | --- | --- | --- |
| **Ensemble Ultra** | S · 6G+ | Общие веса | Ансамбль | Консенсус 4 моделей для сложной фактуры |
| **Ensemble Pro** | S · 4G+ | Общие веса | Ансамбль | Последовательное объединение Transkun + Aria-AMT + ByteDance |
| **MuScriptor Large (1.4B)** | S · 8G (пик ~3.5G) | ~5.6 ГБ | CC BY-NC 4.0 (HF Token) | 48-слойная 1.4B модель с потоковой загрузкой BF16 |
| **MuScriptor Medium (307M)** | S · 6G+ | ~1.2 ГБ | CC BY-NC 4.0 (HF Token) | Мастер настройки HF Token (4 шага) и шифрование DPAPI |
| **Aria-AMT** | A+ · 4G+ | ~426 МБ | Apache-2.0 | Двухпороговая защита тихих нот и динамический курсор |
| **Transkun 2.0** | A · CPU | ~54 МБ | MIT | Встроена в пакет; float32-вход, быстро работает на CPU |
| **ByteDance High-Res** | B · 4G+ | ~165 МБ | CC BY 4.0 (код MIT) | Встроенный CRNN для нот и педали фортепиано |
| **MuScriptor GGUF (Small/Med/Large)** | B / A+ / S · CPU–6G | ~200 МБ–2.6 ГБ | CC BY-NC 4.0 | Опциональные квантованные веса GGUF+Vulkan (через sidecar) |

### Разделение стемов, де-реверберация и анализ

| Модель | Категория / Уровень | VRAM | Описание |
| --- | --- | --- | --- |
| **BS-RoFormer HyperACE v2 / Resurrection / Revive 2** | Разделение · S | 6G+ | Основной, плотно-миксовый и ультрачистый вокальный профиль |
| **BS-RoFormer 6-Stem / ViperX 2-Stage** | Разделение · S | 6G+ | Выделяет фортепиано, гитару, вокал, ударные, бас и прочее |
| **BS-RoFormer 4-Stem** | Разделение · A+ | 6G+ | Высокоточное 4-дорожечное разделение |
| **Mel-Band RoFormer De-Reverb** | Предобработка · S | 6G+ | Снятие реверберации зала перед обработкой |
| **Demucs `htdemucs_ft` / `htdemucs`** | Разделение · B / C | 6G+ / 4G / CPU | Классический и облегченный резервный вариант |
| **Beat This / BTC-ISMIR19 / RMVPE / ADTOF** | Анализ · A / A+ | CPU / Любая | Доли/размер, 170 аккордов, высота вокала, ударные |

---

## FFmpeg (рекомендуется)

Из-за лицензии FFmpeg **не включен в установщик**. Для декодирования MP3 / FLAC / M4A / OPUS установите сборку LGPL:

```powershell
winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
```

---

## Частые вопросы

**1. Почему установщик весит ~32.1 МБ, а при первой установке скачиваются библиотеки?**  
Для разных GPU нужны разные сборки PyTorch (`cu128`, `cu124`, `rocm`, `xpu`, `cpu`), поэтому они загружаются один раз при первичной настройке и полностью сохраняются при обновлениях.

**2. Что делать, если экспериментальный ROCm или XPU не заработал?**  
При сбое установки профиль автоматически откатывается на CPU-версию PyTorch. В любой момент можно открыть ярлык **«Переключение GPU / восстановление среды»** в меню «Пуск» -> `omip` и выбрать `cpu`.

---

## Разработчикам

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

## Лицензия

- Исходный код и установщик: **Некоммерческая лицензия omip (только некоммерческое использование, продажа запрещена)** — см. [LICENSE](LICENSE).
- Встроенный SoundFont `MuseScore_General.sf3`: `src/midi_ai/resources/licenses/MuseScore_General_License.md`.
- Уведомление об адаптации Aria-AMT (Apache-2.0): `src/midi_ai/resources/licenses/Aria_AMT_Apache2_Notice.md`.
- Полный перечень лицензий сторонних компонентов и моделей: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
