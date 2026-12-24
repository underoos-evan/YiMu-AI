# 译幕 AI

**简体中文** | [English](README_EN.md)

[![Release](https://img.shields.io/github/v/release/underoos-evan/YiMu-AI?style=flat-square&color=e67e22)](https://github.com/underoos-evan/YiMu-AI/releases)
[![License](https://img.shields.io/github/license/underoos-evan/YiMu-AI?style=flat-square&color=3b82f6)](LICENSE)
![Platform](https://img.shields.io/badge/Platform-Windows%20x64-0078D6?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square)

Windows 64 位本地视频字幕工作台，把软字幕提取、语音识别与人声分离复听、画面硬字幕 OCR、云端与本地显卡翻译、语义断句校对、时间轴编辑以及硬压/MKV 封装整合进一个 PySide6 桌面程序。

- **当前版本**：`2.6.7`
- **运行平台**：Windows 64 位（Python 3.12）
- **界面语言**：简体中文、繁體中文、English、日本語、한국어、Deutsch、Français、Español、Italiano（默认跟随 Windows 首选显示语言，未覆盖语言回退英语，顶部 `文/A` 可即时切换）

## 界面预览

### 专业模式

![专业模式界面](assets/screenshots/pro-zh.png)

### 简易模式

![简易模式界面](assets/screenshots/simple-zh.png)

### 英文界面（多语言示例）

![英文界面](assets/screenshots/pro-en.png)

## 核心特性

- **三条原文提取路径**：优先读取视频自带软字幕轨；无软字幕时使用本地 Faster-Whisper（内置 `large-v3` 与 `Small` 入口，支持导入外部 CTranslate2 模型或扩展 Qwen3-ASR / Canary-Qwen / Cohere Transcribe / Parakeet TDT / Fun-ASR Nano 及云端 `verbose_json` 接口）；原片带硬字幕时可用本地 PaddleOCR（ONNX CPU）采样识别并与语音结果对照。
- **零 PyTorch 人声分离双轨复听**：通过 `scipy` STFT/ISTFT + ONNX Runtime 运行 UVR MDX-Net（`Kim_Vocal_2.onnx`）。默认原声主听，在弱置信片段或漏听空档自动提取干声复听纠错，也支持全程干声或关闭；成片导出保留原视频音轨。
- **双翻译引擎**：
  - **API 翻译**：预设 OpenAI、DeepSeek、通义千问、豆包、硅基流动、智谱、Claude、Gemini、Ollama 与自定义 OpenAI 兼容接口；支持单模型独立代理、备用服务切换、连通性/模型拉取/短句测试、费用估算与预算上限；API 密钥采用 Windows DPAPI 按当前用户加密存储。
  - **本地显卡翻译**：调用 `llama.cpp`（Vulkan 后端，优先 NVIDIA）通过本机环回地址推理，不联网且加载失败不会回退云端；支持分片续传下载 `Qwen3-4B` / `8B` / `14B` 或导入兼容 GGUF。
- **断句、复核与离线术语**：提供快速、标准、精细三档质量，支持语义断句或沿用原时间轴；内置基于 Wikidata（CC0 1.0）与人工整理的离线多语种术语库（`src/terms22.json`）及作品专名表。
- **时间轴编辑与多格式导出**：支持双语时间轴缩放/循环/状态标色、画面直拖居中吸附（`Alt` 单独移动原文/译文、`Shift` 调字号）、硬字幕避让/遮盖/模糊/马赛克；导出支持 MP4 / MOV 烧录、MKV 多轨软字幕（可选附带开源字体及许可）以及 SRT / ASS / TXT / VTT / LRC / CSV，支持文件夹批量队列与长视频分段续跑。

## 下载预构建成品（推荐普通用户）

完整版内置 Faster-Whisper `large-v3`、`Small`、UVR 人声分离与 PaddleOCR 模型（约 3.57 GB），提供两条免费下载渠道，任选其一即可：

- **渠道一：GitHub Releases（7z 双分卷，推荐）**
  - 前往 [Releases v2.6.7](https://github.com/underoos-evan/YiMu-AI/releases/tag/v2.6.7) 同时下载 `YiMuAI-2.6.7-win64.7z.001`（1,900.0 MB）和 `YiMuAI-2.6.7-win64.7z.002`（1,760.8 MB）。
  - 将两个分卷放在同一目录，使用 7-Zip / Bandizip / WinRAR 解压 `.001` 即可得到单个 `译幕AI.exe`。
- **渠道二：Google Drive（完整 ZIP 单包）**
  - [点击下载 YiMuAI-2.6.7-win64.zip（约 3.57 GB）](https://drive.google.com/file/d/1GmeXWcxlGLKe0e20npImL0G1ZwDKZ2uC/view)
  - 提示：文件超过 100 MB 时 Google Drive 会提示无法扫描病毒，点击「仍然下载（Download anyway）」即可；下载后解压得到 `译幕AI.exe`。

### SHA-256 校验值

| 文件 | 大小 | SHA-256 |
| :--- | :--- | :--- |
| `译幕AI.exe`（解压后单文件） | 3,838,581,791 字节 | `A49BAB857A754F91E8AA345C9088E56F1D72F00810589C18AFB9151F5939ED51` |
| `YiMuAI-2.6.7-win64.7z.001` | 1,992,294,400 字节 | `78F9D22D3945FDF85572EBB6A21B5E18B9CCBFE1F31316E08A12A40F3D8C8FEC` |
| `YiMuAI-2.6.7-win64.7z.002` | 1,846,287,513 字节 | `8B1CEC359D979DE7A023709143BB52284B39C8C164CD8C84F45BE7BB540A45B0` |
| `YiMuAI-2.6.7-win64.zip` | 3,838,582,029 字节 | `8953A396F16B2F50598200540496FEE80B437FA1DE2C5FF4969B63ED97132AA7` |

> 首次双击 `译幕AI.exe` 会在同目录的 `译幕AI` 文件夹自动解包运行库与内置模型，请预留至少 **8 GB** 可用磁盘空间。

## 目录结构

```text
.
├── src/                  # 21 个核心运行时 Python 模块与界面词表/术语库/图标
│   ├── app.py            # 主窗口、界面交互与模式切换入口
│   ├── engine.py         # 识别、翻译、断句、导出核心流水线与 DPAPI 加密
│   ├── speech257.py      # Whisper 滑窗、空档复听与双轨纠错逻辑
│   ├── vocal_sep.py      # 零 PyTorch UVR MDX-Net (Kim_Vocal_2.onnx) 人声分离
│   ├── capture.py        # PaddleOCR 画面字幕采样与识别
│   ├── offline.py        # 本地 llama.cpp Vulkan 服务管理与环回调用
│   ├── qwen3asr.py       # 扩展本地 ASR / ForcedAligner 推理封装
│   ├── semantic.py       # 语义断句与上下文分块
│   ├── lingua.py         # 译文后处理、语言检测与中文标点清理
│   ├── wordbook.py       # Wikidata 离线术语匹配与消歧
│   ├── ui_language.py    # 9 种界面语言实时切换与区域映射
│   ├── simple22.py       # 简易模式界面
│   ├── track.py          # 时间轴控件
│   ├── panels24.py       # 专业模式侧边面板与任务中心
│   ├── layout12.py       # 字幕排版、安全区与智能避让计算
│   ├── fontout.py        # 缺字回退与 MKV 开源字体附加
│   ├── typekit.py        # 字体库管理与样式效果
│   ├── fetch.py          # Hugging Face 模型分片断点续传与哈希校验
│   ├── import24.py       # 外部 CTranslate2 / GGUF / ZIP 模型导入校验
│   ├── speed.py          # 字幕加速缓存与并发调度
│   ├── wheelguard.py     # 滚轮防误触保护
│   ├── ui-languages.json # 9 种界面语言词表
│   ├── terms22.json      # 离线多语种术语库
│   ├── YiMu.ico          # 应用图标
│   └── 使用说明.txt       # 内置帮助文档
├── launcher/
│   └── Launch.cs         # .NET Framework 4 单文件自解压启动器（含 4 MiB 权重还原）
├── scripts/
│   ├── build.ps1         # 编译启动器 + PyInstaller 打包 + 单文件封装脚本
│   ├── pack.py           # 单文件无损字节平面重排打包脚本
│   └── YiMuAI.spec       # PyInstaller 打包配置
├── assets/screenshots/   # README 展示截图
├── notices/              # 第三方开源组件与字体许可声明
├── requirements.txt      # 运行时 Python 依赖
├── requirements-build.txt# 打包构建依赖
├── pyproject.toml        # Ruff 代码格式规范
├── CHANGELOG.md          # 版本更新日志
└── LICENSE               # GNU GPL v3.0
```

## 从源码运行

### 1. 安装 Python 依赖

建议使用 Windows 64 位 + Python 3.12 虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> 如无 NVIDIA CUDA 12 环境，可将 `requirements.txt` 中的 `onnxruntime-gpu` 替换为 `onnxruntime`。

### 2. 准备外部工具与模型（仓库不包含大体积二进制）

由于单文件体量限制及第三方再分发条款，仓库仅包含源码与轻量数据文件。完整运行前，请按需将以下文件放到 `src/` 对应子目录（或通过环境变量 `YIMU_BASE` 指向统一数据目录）：

| 组件 | 放置位置（源码运行） | 用途 |
| :--- | :--- | :--- |
| FFmpeg / FFprobe | `src/bin/ffmpeg.exe`、`src/bin/ffprobe.exe` | 音视频解封装、转码与硬压导出（必需） |
| Whisper Small（CTranslate2） | `src/models/`（`model.bin`、`config.json`、`tokenizer.json`、`vocabulary.txt`） | 本地默认轻量语音识别 |
| Whisper large-v3（CTranslate2） | `src/local/large-v3/` 或通过模型管理导入 | 本地主力全语种语音识别 |
| UVR `Kim_Vocal_2.onnx` | `src/Kim_Vocal_2.onnx` | 强配乐人声分离双轨复听 |
| PaddleOCR ONNX | `src/det.onnx`、`src/rec.onnx` | 画面硬字幕 OCR 识别 |
| llama.cpp（Vulkan） | `src/runtime/llama-server.exe` 及配套 DLL | 本地显卡 GGUF 翻译 |
| 字体文件 | `src/fonts/*.ttf` / `*.otf` | 字幕渲染与 MKV 开源字体附加 |

### 3. 启动程序

```powershell
python src/app.py
```

如需隔离本机配置与输出目录，可先设置 `YIMU_BASE`：

```powershell
$env:YIMU_BASE = "D:\YiMuAI_Data"
python src/app.py
```

## 本地打包单文件 EXE

1. 安装构建依赖：`pip install -r requirements-build.txt`
2. 按上表备齐 `bin/`、`models/`、`runtime/`、`fonts/`、`Kim_Vocal_2.onnx`、`det.onnx`、`rec.onnx` 以及 `work/builtin-large/`（Whisper `large-v3` 权重）。
3. 在仓库根目录执行：

```powershell
.\scripts\build.ps1
```

脚本会编译 `launcher/Launch.cs`、通过 PyInstaller 打包 `scripts/YiMuAI.spec`，再由 `scripts/pack.py` 生成单文件 `work\译幕AI.exe` 并输出 SHA-256。

> 如需直接下载预构建的成品单文件，请参阅上方「下载预构建成品」或前往 [Releases v2.6.7](https://github.com/underoos-evan/YiMu-AI/releases/tag/v2.6.7)。

## 许可协议与第三方声明

- 本仓库源码默认采用 [GNU General Public License v3.0](LICENSE)（与打包的 GPL 版 FFmpeg 及 LGPLv3 PySide6 保持兼容）。
- 第三方组件（FFmpeg、Faster-Whisper、ONNX Runtime、UVR MDX-Net、PaddleOCR / RapidOCR、llama.cpp、开源字体与 Wikidata CC0 术语数据）的完整许可文件均保存在 [notices/](notices/) 目录。
