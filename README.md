# zimuAI — AI 字幕工作台

Windows 桌面字幕生成工具：识别视频画面文字（PaddleOCR，默认整帧扫描任意位置/字号）或语音对白（faster-whisper large-v3 / Parakeet），输出字幕；**默认格式为 ASS**，画面文字按原检测框位置与字号排版，语音字幕底部居中白字黑描边。支持打包成免安装版（目标机无需 Python、CUDA、ffmpeg、模型）。

## 功能

- **画面字幕识别**：默认整帧扫描（`config.ini` `scan_scope=full`），不限于底部字幕；识别任意位置/字号的文字并记录检测框，ASS 通过 `\pos`/`\fs` 还原位置与字号，重叠字幕自动上下避让。可改 `scan_scope=bottom` 只识别底部字幕带。
- **艺术字/竖排增强**：内置 `PP-OCRv6-Manga` ONNX 模型（`det/manga_det.onnx` + `rec/manga_rec.onnx`），适合动画/漫画、描边艺术字、竖排日文/中文；在模型下拉框直接选择即可，普通视频仍用 GPU 的 `PP-OCRv6_medium`。
- **误检控制**：`min_confidence` 置信度过滤、整段静止台标/招牌抑制、角标水印过滤、过小文字与纯符号过滤。
- **语音字幕识别**：支持 faster-whisper（`model.bin`）与 Parakeet TDT（`config.json` + `model.safetensors`）。Whisper 启用词级时间戳；所有 ASR 模型统一做末尾静音裁剪（优先 Silero VAD，失败回退音频能量），字幕不会拖到下一句。
- **默认 ASS**：`ass` 为默认输出格式，也可选 `srt / ssa / vtt / sub / idx`。同名文件自动避让（`.ocr` / `.asr`）。
- **模型与语言**：界面“模型”下拉框扫描 `models/ocr`、`models/asr`，**GPU 加速模型优先且默认选中**（`PP-OCRv6_medium` / `faster-whisper-large-v3`）；放入新模型后点【刷新模型】即可切换。鼠标悬浮下拉框或某个选项会显示模型说明，说明与支持语言由 `config.ini` 的 `[model_descriptions]`、`[model_languages]`、`[language_names]` 配置（支持通配符）。
- **内容筛选**：过滤单字符/纯符号噪声、重复行改写、整份无意义判定，不写空字幕。
- **显卡自适应**：CUDA 12.6（多数 N 卡）与 CUDA 12.9（RTX 50 系/sm_120）双运行时，失败自动回退 CPU。

## 目录结构

```
zimuAI/
├─ zimu/                         自包含开发/打包目录，可整目录迁移
│  ├─ subtitle_studio.py         GUI 主程序（tkinter）
│  ├─ worker_ocr.py / worker_asr.py  识别工作进程
│  ├─ build_portable_envs.py     创建 runtime_ocr / runtime_ocr129 / runtime_asr
│  ├─ build_exe.py               从 zimu 内资源组装 dist/SubtitleStudio
│  ├─ make_portable_zip.py       生成便携 zip
│  ├─ 使用说明.txt / 模型使用手册.txt
│  ├─ config.ini                 OCR/ASR、语言映射、筛选配置
│  ├─ tools/                     识别引擎（hardsub_ocr.py / subtitle_tools.py / subtitle_filter.py）
│  ├─ models/ocr/<模型名>/{det,rec}
│  ├─ models/asr/<模型名>/
│  ├─ bin/                       ffmpeg.exe / ffprobe.exe
│  └─ runtime_ocr{,129}/ runtime_asr/
│  ├─ tools/manga_ocr.py         PP-OCRv6-Manga ONNX 推理（艺术字/竖排增强）
│  ├─ tests/test_regression.py   字幕生成回归测试
├─ tools/                        根目录引擎副本（与 zimu/tools 同步）
└─ config.ini
```

模型、运行时、ffmpeg、`dist/` 不入库，放在 `zimu/` 下即可。

## 环境与源码运行

- Windows 10/11 64 位；NVIDIA 显卡建议 6GB+ 显存；开发机建议 Anaconda Python 3.11。
- 便携运行时已包含 Python/CUDA/PaddleOCR/faster-whisper/transformers 时可直接运行：

```powershell
C:\ProgramData\Anaconda3\python.exe zimu\subtitle_studio.py
```

首次从零重建便携运行时：

```powershell
python zimu\build_portable_envs.py
```

（OCR 与 ASR 必须使用独立环境，避免 Paddle 与 ctranslate2/torch 的 CUDA 库冲突。）

## 模型下载

统一放 `zimu/models/`，详见 `zimu/模型使用手册.txt`。

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"

# OCR（PP-OCRv6_medium 已是官方最高档）
.\zimu\runtime_asr\python.exe -m huggingface_hub.cli.hf download PaddlePaddle/PP-OCRv6_medium_det --local-dir .\zimu\models\ocr\PP-OCRv6_medium\det
.\zimu\runtime_asr\python.exe -m huggingface_hub.cli.hf download PaddlePaddle/PP-OCRv6_medium_rec --local-dir .\zimu\models\ocr\PP-OCRv6_medium\rec

# Whisper / Parakeet
.\zimu\runtime_asr\python.exe -m huggingface_hub.cli.hf download Systran/faster-whisper-large-v3 --local-dir .\zimu\models\asr\faster-whisper-large-v3
.\zimu\runtime_asr\python.exe -m huggingface_hub.cli.hf download nvidia/parakeet-tdt-0.6b-v3 --local-dir .\zimu\models\asr\parakeet-tdt-0.6b-v3
```

## 回归测试

```powershell
.\zimu\runtime_ocr\python.exe -m unittest discover -s .\zimu\tests -v
```

覆盖：OCR 空白间隔结束时间、误检过滤、ASS 位置/转义/防重叠、ASR 静音裁剪兜底。

## 打包

```powershell
python zimu\build_exe.py            # 生成 zimu\dist\SubtitleStudio\SubtitleStudio.exe
python zimu\make_portable_zip.py    # 生成 zimu\dist\SubtitleStudio_portable.zip
```

`zimu/` 内已包含所需运行时、模型、ffmpeg、tools、config 和说明文档，复制整个 `zimu/` 到另一台电脑即可继续开发或打包。分发包同样保留 `使用说明.txt` 与 `模型使用手册.txt`。
