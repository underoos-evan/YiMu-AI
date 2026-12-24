# YiMu AI

[简体中文](README.md) | **English**

[![Release](https://img.shields.io/github/v/release/underoos-evan/YiMu-AI?style=flat-square&color=e67e22)](https://github.com/underoos-evan/YiMu-AI/releases)
[![License](https://img.shields.io/github/license/underoos-evan/YiMu-AI?style=flat-square&color=3b82f6)](LICENSE)
![Platform](https://img.shields.io/badge/Platform-Windows%20x64-0078D6?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square)

A local Windows 64-bit video subtitle workbench built with PySide6. It combines soft-subtitle extraction, speech recognition with vocal-separation re-listening, hard-subtitle OCR, cloud and local GPU translation, semantic segmentation, timeline editing, and hardsub / multi-track MKV export in one desktop application.

- **Current Version**: `2.6.7`
- **Platform**: Windows 64-bit (Python 3.12)
- **Interface Languages**: Simplified Chinese, Traditional Chinese, English, Japanese, Korean, German, French, Spanish, and Italian (follows the Windows display language by default, falls back to English for unsupported locales, and switches live from the top-right `文/A` menu)

## Screenshots

### Pro Mode (Timeline, Dual Tracks & Proofreading)

![Pro Mode (English)](assets/screenshots/pro-en.png)

### Pro Mode (Chinese UI)

![Pro Mode (Chinese)](assets/screenshots/pro-zh.png)

### Simple Mode (Quick Single-File Workflow)

![Simple Mode](assets/screenshots/simple-zh.png)

## Key Features

- **Three Source-Extraction Paths**: Extracts the first embedded text subtitle track when available; otherwise runs local Faster-Whisper (built-in `large-v3` and `Small` entries, plus external CTranslate2 import, optional Qwen3-ASR / Canary-Qwen / Cohere Transcribe / Parakeet TDT / Fun-ASR Nano local extensions, and OpenAI-compatible `verbose_json` cloud ASR); for videos with burned-in subtitles, runs local PaddleOCR (ONNX CPU) sampling and cross-checks OCR output against speech recognition.
- **Zero-PyTorch Vocal Separation & Dual-Track Re-Listening**: Runs UVR MDX-Net (`Kim_Vocal_2.onnx`) via `scipy` STFT/ISTFT and ONNX Runtime. By default it transcribes the original audio track and triggers vocal separation automatically on low-confidence segments or missed speech gaps; full-vocal mode or disabling separation is also configurable. Exported videos always keep the original audio track.
- **Two Translation Backends**:
  - **API Translation**: Presets for OpenAI, DeepSeek, Qwen (DashScope), Doubao (Volcengine), SiliconFlow, Zhipu, Claude, Gemini, Ollama, and custom OpenAI-compatible endpoints. Each model is stored as an independent profile with per-service proxy, fallback provider, network/model/generation checks, cost estimation, and budget/request caps. API keys are encrypted per Windows user via DPAPI.
  - **Local GPU Translation**: Runs `llama.cpp` (Vulkan backend, preferring NVIDIA GPUs) over localhost loopback only—fully offline, and never falls back to cloud APIs if loading fails. Supports resumable downloads of `Qwen3-4B-Instruct-2507-Q4_K_M`, `Qwen3-8B`, and `Qwen3-14B` or importing compatible GGUF models.
- **Segmentation, Review & Offline Glossary**: Fast, Standard, and Fine quality tiers supporting length/duration/pause/semantic re-segmentation or preserving original timestamps. Includes an offline multilingual terminology dictionary (`src/terms22.json`) built from Wikidata (CC0 1.0) and curated entries, plus per-project `source=target` glossaries.
- **Timeline Editing & Multi-Format Export**: Synchronized bilingual timeline with zoom, pan, loop playback, drag-to-retime, and color-coded status markers (conflict/missing, duration/reading-speed warning, pending review, reviewed). Drag subtitles directly on the paused video with center snap (`Alt+drag` to move source/target independently, `Shift+drag` to resize). Supports smart avoidance, solid masks, and Gaussian blur/mosaic regions (for MP4/MOV) over burned-in subtitles. Exports burned-in MP4/MOV, multi-track MKV (optionally embedding bundled OFL fonts and licenses), plus SRT, ASS, TXT, VTT, LRC, and CSV, with folder batch queues and automatic segmented recovery for videos longer than ~10 minutes.

## Download Prebuilt Binary

The full standalone package (~3.57 GB) bundles Faster-Whisper `large-v3`, `Small`, UVR vocal separation, and PaddleOCR models. Choose either download mirror:

- **Option 1: GitHub Releases (2-part 7z archive, recommended)**
  - Download both `YiMuAI-2.6.7-win64.7z.001` (1,900.0 MB) and `YiMuAI-2.6.7-win64.7z.002` (1,760.8 MB) from [Releases v2.6.7](https://github.com/underoos-evan/YiMu-AI/releases/tag/v2.6.7).
  - Place both files in the same folder and extract `.001` with 7-Zip / Bandizip / WinRAR to get `译幕AI.exe`.
- **Option 2: Google Drive (single ZIP archive)**
  - [Download YiMuAI-2.6.7-win64.zip (~3.57 GB)](https://drive.google.com/file/d/1GmeXWcxlGLKe0e20npImL0G1ZwDKZ2uC/view)
  - Note: For files over 100 MB, Google Drive shows a virus-scan warning—click **Download anyway**, then unzip to get `译幕AI.exe`.

### SHA-256 Checksums

| File | Size | SHA-256 |
| :--- | :--- | :--- |
| `译幕AI.exe` (extracted standalone EXE) | 3,838,581,791 bytes | `A49BAB857A754F91E8AA345C9088E56F1D72F00810589C18AFB9151F5939ED51` |
| `YiMuAI-2.6.7-win64.7z.001` | 1,992,294,400 bytes | `78F9D22D3945FDF85572EBB6A21B5E18B9CCBFE1F31316E08A12A40F3D8C8FEC` |
| `YiMuAI-2.6.7-win64.7z.002` | 1,846,287,513 bytes | `8B1CEC359D979DE7A023709143BB52284B39C8C164CD8C84F45BE7BB540A45B0` |
| `YiMuAI-2.6.7-win64.zip` | 3,838,582,029 bytes | `8953A396F16B2F50598200540496FEE80B437FA1DE2C5FF4969B63ED97132AA7` |

> On first launch, `译幕AI.exe` unpacks its runtime, FFmpeg, OCR models, vocal separator, and Whisper weights next to the executable. Please keep at least **8 GB** of free disk space.

## Repository Layout

```text
.
├── src/                  # 21 core runtime Python modules + UI translations, glossary & icon
│   ├── app.py            # Main window, UI interactions & mode switching
│   ├── engine.py         # ASR, translation, segmentation, export pipeline & DPAPI encryption
│   ├── speech257.py      # Whisper sliding-window, gap re-listening & dual-track recovery
│   ├── vocal_sep.py      # Zero-PyTorch UVR MDX-Net (Kim_Vocal_2.onnx) vocal separation
│   ├── capture.py        # PaddleOCR frame sampling & recognition
│   ├── offline.py        # Local llama.cpp Vulkan server & loopback inference
│   ├── qwen3asr.py       # Extended local ASR / ForcedAligner wrapper
│   ├── semantic.py       # Semantic segmentation & chunking
│   ├── lingua.py         # Post-processing, language checks & Chinese punctuation cleanup
│   ├── wordbook.py       # Offline Wikidata glossary matching & disambiguation
│   ├── ui_language.py    # Live 9-language UI switcher & locale mapping
│   ├── simple22.py       # Simple mode UI
│   ├── track.py          # Timeline widget
│   ├── panels24.py       # Pro mode panels & task center
│   ├── layout12.py       # Subtitle layout, safe margins & smart avoidance
│   ├── fontout.py        # Font fallback & MKV open-source font attachment
│   ├── typekit.py        # Font library & style effects
│   ├── fetch.py          # Resumable Hugging Face model downloads with hash verification
│   ├── import24.py       # External CTranslate2 / GGUF / ZIP model importer
│   ├── speed.py          # Acceleration cache & concurrency scheduling
│   ├── wheelguard.py     # Scroll-wheel protection for form controls
│   ├── ui-languages.json # 9-language UI translation table
│   ├── terms22.json      # Offline multilingual glossary
│   ├── YiMu.ico          # Application icon
│   └── 使用说明.txt       # Built-in user manual (Chinese)
├── launcher/
│   └── Launch.cs         # .NET Framework 4 single-file self-extracting launcher
├── scripts/
│   ├── build.ps1         # Launcher build + PyInstaller + single-file packaging script
│   ├── pack.py           # Lossless 4 MiB byte-plane single-file packager
│   └── YiMuAI.spec       # PyInstaller spec
├── assets/screenshots/   # README screenshots
├── notices/              # Third-party open-source & font license notices
├── requirements.txt      # Runtime Python dependencies
├── requirements-build.txt# Packaging dependencies
├── pyproject.toml        # Ruff formatting configuration
├── CHANGELOG.md          # Release history
└── LICENSE               # GNU GPL v3.0
```

## Run from Source

### 1. Install Dependencies

Requires Windows 64-bit and Python 3.12:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> Without an NVIDIA CUDA 12 environment, replace `onnxruntime-gpu` in `requirements.txt` with `onnxruntime`.

### 2. Prepare External Binaries & Models

Large weights and third-party binaries are excluded from this repository. Place the components you need under `src/` (or point `YIMU_BASE` to a dedicated data folder):

| Component | Path (Source Mode) | Purpose |
| :--- | :--- | :--- |
| FFmpeg / FFprobe | `src/bin/ffmpeg.exe`, `src/bin/ffprobe.exe` | Demuxing, transcoding, and export (required) |
| Whisper Small (CTranslate2) | `src/models/` (`model.bin`, `config.json`, `tokenizer.json`, `vocabulary.txt`) | Default lightweight local ASR |
| Whisper large-v3 (CTranslate2) | `src/local/large-v3/` (or import in Model Manager) | Primary multilingual local ASR |
| UVR `Kim_Vocal_2.onnx` | `src/Kim_Vocal_2.onnx` | Vocal separation for dual-track re-listening |
| PaddleOCR ONNX | `src/det.onnx`, `src/rec.onnx` | Hard-subtitle OCR |
| llama.cpp (Vulkan) | `src/runtime/llama-server.exe` + DLLs | Local GPU GGUF translation |
| Fonts | `src/fonts/*.ttf` / `*.otf` | Subtitle rendering & MKV font attachment |

### 3. Launch

```powershell
python src/app.py
```

To keep config, projects, and exports in an isolated directory:

```powershell
$env:YIMU_BASE = "D:\YiMuAI_Data"
python src/app.py
```

## Build Single-File Executable

1. Install build dependencies: `pip install -r requirements-build.txt`
2. Place `bin/`, `models/`, `runtime/`, `fonts/`, `Kim_Vocal_2.onnx`, `det.onnx`, `rec.onnx`, and `work/builtin-large/` (Whisper `large-v3`).
3. Run from the repository root:

```powershell
.\scripts\build.ps1
```

This compiles `launcher/Launch.cs`, packages `scripts/YiMuAI.spec` with PyInstaller, and produces `work\译幕AI.exe` with its SHA-256 hash.

## License & Third-Party Notices

- Source code in this repository is licensed under the [GNU General Public License v3.0](LICENSE) (compatible with bundled GPL FFmpeg and LGPLv3 PySide6).
- Full license notices for FFmpeg, Faster-Whisper, ONNX Runtime, UVR MDX-Net, PaddleOCR / RapidOCR, llama.cpp, bundled fonts, and Wikidata CC0 terminology data are included in [notices/](notices/).
