# zimuAI — AI 字幕工作台

Windows 桌面字幕生成工具：识别视频画面文字（默认 PP-OCRv6-Manga 整帧扫描任意位置/字号，支持艺术字与竖排多列）或语音对白（默认 faster-whisper large-v3，也支持 Parakeet 等），输出字幕；**默认格式为 ASS**，画面字幕默认避让原文字框（也可跟随原位置或底部居中），语音字幕底部居中白字黑描边。支持打包成免安装版（目标机无需 Python、CUDA、ffmpeg、模型）。

## 功能

- **画面字幕识别**：默认整帧扫描（`config.ini` `scan_scope=full`），不限于底部字幕；支持同一帧多个对话气泡/多路画面文字并行追踪，各自按检测框通过 ASS `\pos`/`\fs` 还原位置与字号，重叠字幕自动上下避让。可改 `scan_scope=bottom` 只识别底部字幕带。
- **艺术字/竖排增强（默认引擎）**：内置 `PP-OCRv6-Manga` ONNX 模型（`det/manga_det.onnx` + `rec/manga_rec.onnx`），适合动画/漫画、描边艺术字、竖排日文/中文，多列竖排按从右到左还原列序；识别裁剪沿文字阅读方向自动留出少量余量（横排左右 8%、上下 5%，竖排上下 3%），找回贴边句末句号/括号/列尾引号并稳定小假名，同时过滤低置信背景色块误检。CPU ONNX 推理，运行环境安装 onnxruntime-gpu/directml 时自动优先 GPU，失败回退 CPU。也可手动切换到 GPU 的 `PP-OCRv6_medium`。
- **字幕布局与格式**：支持 `ass / srt / ssa / vtt / sub / idx`，默认 `ass`。ASS/SSA 按视频真实分辨率（含旋转）建立画布，字号按检测框标定；竖排保持原分列与换行，不自动换行/拆列，空间不足时逐级缩小字号。`字幕布局` 可选 避让原文字框（默认）/ 跟随原文字位置 / 底部居中；选择 SRT 等不支持定位的格式时该选项自动隐藏。同名文件自动避让（`.ocr` / `.asr`）。
- **误检控制**：`min_confidence` 置信度过滤、近似全程静止台标/招牌抑制（不误伤左右侧持续数秒的对话气泡）、角标水印过滤、过小文字与纯符号过滤，以及 Manga 引擎的异常宽短背景块误检过滤。
- **语音字幕识别**：支持 faster-whisper（`model.bin`，默认 `faster-whisper-large-v3`）、Parakeet TDT/CTC（日语微调版 `parakeet-tdt-0.6b-ja` 已内置 `auto,ja` 规则）与 Qwen3-ASR。Whisper 默认启用词级时间戳，特殊转换版模型（如 anime-whisper）首次加载会用独立子进程探测，不支持时自动改为按所选 VAD 切段识别，避免原生崩溃。多声道（5.1/7.1）音轨提取时显式保留中置对白并混入左右声道，避免默认 `-ac 1` 丢对白导致幻觉/漏句。所有 ASR 模型统一按所选单一 VAD 裁剪开头/末尾静音（TEN VAD 默认 / Silero VAD / 能量检测），词级对齐异常时自动退回普通分段重试。
- **模型与语言**：界面“模型”下拉框扫描 `models/ocr`、`models/asr`，默认选中 `PP-OCRv6-Manga` / `faster-whisper-large-v3`；**只使用当前选中的模型，不会自动切换**。基础包内置轻量模型：画面 `PP-OCRv6_medium`、`PP-OCRv6-Manga`；语音 `faster-whisper-large-v3`、`parakeet-tdt-0.6b-ja`。可选模型（画面 `PP-OCRv5_server`；语音 `parakeet-tdt-0.6b-v3`、`anime-whisper`、`Qwen3-ASR-0.6B`）通过界面【下载可选模型】或命令行下载，固定使用国内镜像 `hf-mirror.com`，支持断点续传。鼠标悬浮下拉框或选项显示模型说明，说明与支持语言由 `config.ini` 的 `[model_descriptions]`、`[model_languages]`、`[language_names]` 配置（支持通配符）；CPU 模型悬浮框红字提示“CPU 运行（较慢）”。两个选项卡各带【还原默认】按钮。
- **翻译字幕入口**：右下角【翻译字幕】菜单列出 AiNiee / GalTransl / LinguaGacha / DreamSavior，点击用浏览器打开对应工具网站。
- **内容筛选**：过滤单字符/纯符号噪声、重复行改写、整份无意义判定，不写空字幕。
- **显卡自适应**：CUDA 12.6（多数 N 卡）与 CUDA 12.9（RTX 50 系/sm_120）双运行时，失败自动回退 CPU。

## 目录结构

```
zimuAI/
├─ zimu/                         自包含开发/打包目录，可整目录迁移
│  ├─ subtitle_studio.py         GUI 主程序（tkinter）
│  ├─ worker_ocr.py / worker_asr.py  识别工作进程
│  ├─ download_optional_models.py    可选模型下载脚本（hf-mirror.com）
│  ├─ build_portable_envs.py     创建 runtime_ocr / runtime_ocr129 / runtime_asr
│  ├─ build_exe.py               从 zimu 内资源组装 dist/SubtitleStudio
│  ├─ make_portable_zip.py       生成便携 zip
│  ├─ 使用说明.txt / 模型使用手册.txt  用户手册（只讲怎么用）
│  ├─ doc/                       进阶文档（技术细节与参数.txt / 模型扩展与下载.txt）
│  ├─ config.ini                 OCR/ASR、语言映射、筛选配置
│  ├─ tools/                     识别引擎（hardsub_ocr.py / subtitle_tools.py / subtitle_filter.py / manga_ocr.py）
│  ├─ tests/test_regression.py   字幕生成回归测试
│  ├─ models/ocr/<模型名>/{det,rec}
│  ├─ models/asr/<模型名>/
│  ├─ bin/                       ffmpeg.exe / ffprobe.exe
│  └─ runtime_ocr{,129}/ runtime_asr/
├─ tools/                        根目录引擎副本（与 zimu/tools 同步）
└─ config.ini
```

模型、运行时、ffmpeg、`dist/` 不入库，放在 `zimu/` 下即可。

## 环境与源码运行

- Windows 10/11 64 位；NVIDIA 显卡建议 6GB+ 显存；开发机建议 Anaconda Python 3.11。
- 便携运行时已包含 Python/CUDA/PaddleOCR/onnxruntime/faster-whisper/transformers 时可直接运行：

```powershell
C:\ProgramData\Anaconda3\python.exe zimu\subtitle_studio.py
```

首次从零重建便携运行时：

```powershell
python zimu\build_portable_envs.py
```

（OCR 与 ASR 必须使用独立环境，避免 Paddle 与 ctranslate2/torch 的 CUDA 库冲突。）

## 模型下载

统一放 `zimu/models/`，详见 `zimu/模型使用手册.txt`（进阶细节见 `zimu/doc/模型扩展与下载.txt`）。可选模型推荐直接用界面【下载可选模型】或脚本：

```powershell
.\zimu\runtime_asr\python.exe zimu\download_optional_models.py --all
```

手动下载示例（固定走 `hf-mirror.com`）：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"

# OCR：PP-OCRv6_medium（通用横字幕）/ PP-OCRv6-Manga 可从 neavo/PP-OCRv6-Manga 获取
.\zimu\runtime_asr\python.exe -m huggingface_hub.cli.hf download PaddlePaddle/PP-OCRv6_medium_det --local-dir .\zimu\models\ocr\PP-OCRv6_medium\det
.\zimu\runtime_asr\python.exe -m huggingface_hub.cli.hf download PaddlePaddle/PP-OCRv6_medium_rec --local-dir .\zimu\models\ocr\PP-OCRv6_medium\rec

# Whisper / Parakeet
.\zimu\runtime_asr\python.exe -m huggingface_hub.cli.hf download Systran/faster-whisper-large-v3 --local-dir .\zimu\models\asr\faster-whisper-large-v3
```

## 回归测试

```powershell
.\zimu\runtime_ocr\python.exe -m unittest discover -s .\zimu\tests -v
```

覆盖：OCR 空白间隔结束时间、误检过滤、ASS 位置/转义/防重叠与多列竖排、多语言排版、模型配置/可选模型、ASR 静音裁剪（含开头静音）、多声道下混、Manga 误检过滤等 32 项。

## 打包

```powershell
python zimu\build_exe.py            # 生成 zimu\dist\SubtitleStudio\SubtitleStudio.exe
python zimu\make_portable_zip.py    # 生成 zimu\dist\SubtitleStudio_portable.zip
```

`zimu/` 内已包含所需运行时、模型、ffmpeg、tools、config 和说明文档，复制整个 `zimu/` 到另一台电脑即可继续开发或打包。分发包同样保留 `使用说明.txt` 与 `模型使用手册.txt`。
