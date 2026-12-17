# zimuAI — AI 字幕工作台

Windows 桌面字幕生成工具：识别视频画面里的**硬字幕**（PaddleOCR）或**语音**（faster-whisper large-v3 / NVIDIA Parakeet TDT 0.6B v3），输出 `srt / ass / ssa / vtt / sub / idx` 字幕，并可打包成“解压即用”的免安装版本（目标电脑无需 Python、CUDA、ffmpeg、模型）。

---

## 一、功能概览

- **双选项卡**：画面识别（OCR）、语音识别（ASR），共用同一块 GPU，同一时间只允许一个任务运行。
- **模型下拉框与语言**：两个选项卡各有“模型”下拉框，分别列出 `models/ocr/` 与 `models/asr/` 下的模型文件夹（画面模型需含 `det/`、`rec/`；语音模型支持 Whisper 的 `model.bin` 与 Parakeet 的 `model.safetensors`），选择会被记住；放入新模型文件夹后点【刷新模型】即可切换，无需重启。**默认语言下拉框会按当前模型只显示其支持的语言**，对应关系在 `config.ini` 的 `[model_languages]` / `[language_names]` 中维护，可自行增删。
- **语音模型**：默认 `faster-whisper-large-v3`（支持中文/日语/英语等）；另内置 `parakeet-tdt-0.6b-v3`（英文等欧洲语言，**不支持中文/日语**，强制中文/日语会直接报错提示）。
- **批量处理**：视频/文件夹拖入窗口，整批只加载一次模型；已有字幕（`.srt/.ass/.ssa/.vtt/.sub/.idx/.sup/.smi`）自动跳过。
- **界面**：中文，tkinter；禁止手动缩放窗口，宽度固定、高度随当前页行数变化，启动居中，跟随 Windows 系统 DPI（125%/150%/200%）。
- **操作**：拖拽、右键菜单（重跑此视频 / 重跑所有失败项 / 打开字幕所在位置 / 复制失败原因 / 从列表移除）、多选（Ctrl/Shift）、`Ctrl+A` 全选、`Delete` 移除、清空列表、记住上次目录。
- **进度**：每个视频显示阶段（判断字幕语言 → 抽帧识别 → 写入字幕 / 提取音频 → 识别语音 → 写入字幕）与耗时、预计剩余时间、完成后提示音 + 弹窗。
- **运行控制**：开始处理 → 暂停处理（可继续）/ 终止处理；运行或暂停期间锁定语言、格式、选择按钮。
- **字幕内容筛选**（`tools/subtitle_filter.py`）：删除单字符噪声、纯数字符号行；语音识别把纯重复行（`啊啊啊`、`mmm`）改写为 `啊——`；逐行/逐句打分；整份重复度过高或全部无效则判定为无效字幕，不写文件。
- **显卡自动适配**：CUDA 12.6 运行时（算力 < 10）与 CUDA 12.9 运行时（算力 >= 10，RTX 50 系 / sm_120）；GPU 不可用或推理失败自动回退 CPU。
- **免安装分发包**：PyInstaller 打包 exe + 三个便携 Python 运行时 + 模型 + ffmpeg，压缩为 zip。

---

## 二、目录结构

```
zimuAI/
├─ zimu/                              可整体迁移的自包含开发/打包目录
│  ├─ subtitle_studio.py              GUI 主程序（tkinter）
│  ├─ worker_ocr.py                   画面识别工作进程（向 GUI 输出 JSON 行事件）
│  ├─ worker_asr.py                   语音识别工作进程
│  ├─ build_portable_envs.py          用 conda 在 zimu 下创建 runtime_ocr / runtime_ocr129 / runtime_asr
│  ├─ build_exe.py                    用 PyInstaller 从 zimu 内资源组装 dist/SubtitleStudio
│  ├─ make_portable_zip.py            把 dist/SubtitleStudio 压成 zip
│  ├─ 使用说明.txt                     给最终用户的一页说明（会打进分发包）
│  ├─ 模型使用手册.txt                 模型下载/扩展/语言配置说明（界面【模型手册】打开）
│  ├─ config.ini                      程序配置（与根目录同步，含 [model_languages] / [language_names]）
│  ├─ tools/                          识别引擎副本（随 zimu 一并迁移/打包）
│  │  ├─ hardsub_ocr.py               PaddleOCR 硬字幕识别 + 字幕段合并（含中文路径兼容）
│  │  ├─ subtitle_tools.py            字幕读取/写入/格式转换
│  │  └─ subtitle_filter.py           字幕内容正则清洗与有效性投票判定
│  ├─ subtitle_generator_standalone.py  旧版独立语音字幕 CLI（可选，legacy）
│  ├─ subtitle_generator_standalone.spec
│  └─ build.bat                       旧版独立 CLI 的打包脚本（可选，legacy）
├─ tools/                             识别引擎（根目录，与 zimu/tools 同步，供旧 CLI 使用）
├─ config.ini                         主配置（OCR、筛选规则、模型语言列表等）
├─ requirements-ocr.txt               OCR 运行时依赖（Python 3.11）
├─ requirements-asr.txt               ASR 运行时依赖（Python 3.13）
├─ requirements-dev.txt               打包机依赖（PyInstaller）
└─ README.md
```

> `zimu/` 是完整自包含目录：`tools/`、`config.ini`、模型、ffmpeg、便携运行时都在 `zimu/` 内，复制整个 `zimu/` 即可到另一台电脑开发或打包；根目录 `tools/`、`config.ini` 与 `zimu/` 内保持同步。
> 模型、ffmpeg、便携运行时、`dist/`、`build/` 均未入库，按下面步骤生成/下载到 `zimu/` 下：
>
> ```
> zimu/models/
> ├─ ocr/<画面模型名>/det、rec      画面识别模型（如 PP-OCRv6_medium）
> └─ asr/<语音模型名>/              语音识别模型（faster-whisper-large-v3、parakeet-tdt-0.6b-v3）
> zimu/bin/                         ffmpeg.exe、ffprobe.exe
> zimu/runtime_ocr{,129}/           便携 OCR 运行时（由 build_portable_envs.py 生成）
> zimu/runtime_asr/                 便携 ASR 运行时（由 build_portable_envs.py 生成）
> ```

---

## 三、环境要求

| 项目 | 说明 |
|---|---|
| 系统 | Windows 10/11 64 位 |
| GPU | NVIDIA 显卡，建议 ≥ 6GB 显存，驱动尽量新（无需单独装 CUDA Toolkit）；无 N 卡也能用 CPU 兜底，但慢很多 |
| 开发 Python | 打包机建议 Anaconda + Python 3.11（带 tkinter、PyInstaller）；OCR 运行时用 Python 3.11；ASR 运行时用 Python 3.13 |
| conda | 仅构建便携运行时需要（`conda create -p ...`）；也可用 miniconda/mamba 等价命令 |
| FFmpeg | 源码运行需要 `ffmpeg.exe` 与 `ffprobe.exe`（放 `zimu/bin/` 或加入 PATH）；打包时从 `build_exe.py` 的 `FFMPEG_BIN` 复制 |
| 网络 | 首次下载 pip 包（约 7 GB）与模型（约 6 GB）；模型建议用 `hf-mirror.com` 镜像 |

---

## 四、快速开始（源码运行）

```powershell
git clone https://github.com/allrobot/zimuAI.git
cd zimuAI
```

### 1. 准备 OCR 运行时（Python 3.11，PaddleOCR）

老显卡（算力 < 10，覆盖 GTX 10 系 ~ RTX 40 系，CUDA 12.6）：

```powershell
conda create -p .\runtime\ocr126 python=3.11 -y
.\runtime\ocr126\python.exe -m pip install paddlepaddle-gpu==3.3.0 `
    -i https://www.paddlepaddle.org.cn/packages/stable/cu126/ `
    --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple
.\runtime\ocr126\python.exe -m pip install -r requirements-ocr.txt `
    -i https://pypi.tuna.tsinghua.edu.cn/simple
```

新显卡（算力 >= 10，如 RTX 50 系 / sm_120，CUDA 12.9）：把上面的 `cu126` 换成 `cu129`，`runtime\ocr126` 换成 `runtime\ocr129`。
> 注意：Paddle 官方 `cu128` 渠道只有 Linux 轮子，Windows 上用 `cu129` 承载 sm_100/120 内核。`runtime_ocr129` 必须保留自己的 cuDNN 9.9 / cuBLAS 12.9（例如 `pip install nvidia-cudnn-cu12==9.9.* nvidia-cublas-cu12==12.9.*`，具体与 Paddle cu129 轮子匹配），不能复用 12.6 的库。

### 2. 准备 ASR 运行时（Python 3.13，faster-whisper + transformers/torch）

```powershell
conda create -p .\runtime\asr313 python=3.13 -y
.\runtime\asr313\python.exe -m pip install -r requirements-asr.txt `
    -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> OCR 与 ASR 必须用两个独立环境：Paddle 与 ctranslate2/torch 的 CUDA 库会冲突。
> Python 3.13 可同时安装 `faster-whisper==1.2.1`（Whisper 模型）与 `transformers==5.27.1` + `torch==2.15.0`（Parakeet 模型）。

### 3. 下载模型

模型统一放在 `zimu/models/ocr/`（画面）与 `zimu/models/asr/`（语音）下，每个模型一个文件夹；
界面“模型”下拉框会自动列出这些文件夹（详细说明见 `zimu/模型使用手册.txt`，也支持通过 `config.ini` 自定义模型对应语言）。

**OCR 模型**（`PP-OCRv6_medium_det`、`PP-OCRv6_medium_rec`，来自 hf-mirror 镜像的 `PaddlePaddle/*` 仓库）：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
pip install -U "huggingface_hub[cli]"
huggingface-cli download PaddlePaddle/PP-OCRv6_medium_det --local-dir zimu/models/ocr/PP-OCRv6_medium/det
huggingface-cli download PaddlePaddle/PP-OCRv6_medium_rec --local-dir zimu/models/ocr/PP-OCRv6_medium/rec
```

目录里实际需要 `inference.pdiparams`、`inference.json`、`inference.yml`（可选 `README.md`），结构为：

```
models/ocr/PP-OCRv6_medium/
├─ det/   inference.pdiparams + inference.json + inference.yml
└─ rec/   inference.pdiparams + inference.json + inference.yml
```

`config.ini` 中 `[hardsub_ocr]` 默认 `models_root=models/ocr`、`model_dir=models/ocr/PP-OCRv6_medium`。
也可以在模型文件夹里放一个 `model.json`（`{"detection_model_name": "...", "recognition_model_name": "..."}`）指定 PaddleOCR 模型名。

**Whisper large-v3 模型**：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
huggingface-cli download Systran/faster-whisper-large-v3 --local-dir zimu/models/asr/faster-whisper-large-v3
```

需要的文件：`model.bin`、`config.json`、`tokenizer.json`、`vocabulary.json`（或 `vocabulary.txt`）等。
`worker_asr.py` 也会自动查找 Hugging Face 缓存 `~/.cache/huggingface/hub/models--Systran--faster-whisper-large-v3/snapshots/*`。

**Parakeet 模型**（`nvidia/parakeet-tdt-0.6b-v3`，来自 `hf-mirror.com`，约 2.5 GB）：

`snapshot_download` 在部分网络环境下会报 `LocalEntryNotFoundError`，可直接用 curl 下载：

```powershell
$base = "https://hf-mirror.com/nvidia/parakeet-tdt-0.6b-v3/resolve/main"
$dst = "zimu/models/asr/parakeet-tdt-0.6b-v3"
New-Item -ItemType Directory -Force -Path $dst | Out-Null
foreach ($f in "config.json", "generation_config.json", "processor_config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors") {
    curl.exe -L --retry 5 -o "$dst/$f" "$base/$f"
}
```

目录结构（`model.safetensors` 约 2.4 GB）：

```
models/asr/parakeet-tdt-0.6b-v3/
├─ config.json              model_type=parakeet_tdt, architectures=["ParakeetForTDT"]
├─ processor_config.json
├─ tokenizer.json / tokenizer_config.json
├─ generation_config.json
└─ model.safetensors
```

`worker_asr.py` 按文件夹内容自动识别引擎：有 `model.bin` → faster-whisper；`config.json` 含 `parakeet` 或只有 `model.safetensors` → transformers（`AutoProcessor` + `AutoModelForTDT`）。
Parakeet v3 支持 25 种欧洲语言（英语、法语、德语、西班牙语等），**不支持中文/日语**；界面选“中文/日语”并搭配 Parakeet 时会直接提示切换模型。
`--lang auto`（默认语言）时 Parakeet 按模型自身语言能力识别，非欧洲语言可能识别为空或少量误识别，中文/日语视频请使用 Whisper。

### 4. 准备 FFmpeg

把 `ffmpeg.exe`、`ffprobe.exe` 放到 `zimu/bin/`（源码运行时 GUI 与工具优先使用它），或把它们加入系统 PATH。

### 5. 启动界面

```powershell
C:\ProgramData\Anaconda3\python.exe zimu\subtitle_studio.py
```

- GUI 会按顺序探测解释器：`app_config.json` 中保存的 `ocr_python` / `asr_python` → `dist` 内置 `runtime_*` → 常见 conda 路径 → PATH 中的 `python`。
- 如果自动探测不到，可在 `zimu/app_config.json` 手动写入绝对路径：

```json
{
  "ocr_python": "C:\\path\\to\\runtime\\ocr126\\python.exe",
  "asr_python": "C:\\path\\to\\runtime\\asr313\\python.exe"
}
```

- 首次启动需要 `import paddleocr` / `import faster_whisper` 探测，可能等待数秒。

---

## 五、打包“解压即用”分发包

打包机需要：Python 3.11（Anaconda 即可，带 tkinter）、`pip install -r requirements-dev.txt`（PyInstaller）、conda、ffmpeg、模型。

```powershell
# 1) 在 zimu 下生成三个便携运行时：zimu/runtime_ocr、runtime_ocr129、runtime_asr
python zimu\build_portable_envs.py

# 2) 从 zimu 内资源组装 zimu/dist/SubtitleStudio（PyInstaller + workers + tools + 模型 + ffmpeg + VC 运行库 DLL）
python zimu\build_exe.py

# 3) 压缩为分发包（输出 zimu/dist/SubtitleStudio_portable.zip）
python zimu\make_portable_zip.py
```

**打包所需的资源全部位于 `zimu/` 下：**

- 画面模型：`zimu/models/ocr/<模型名>/`（`build_exe.py` 复制到 `zimu/dist/SubtitleStudio/models/ocr/`）
- 语音模型：`zimu/models/asr/<模型名>/`（复制到 `zimu/dist/SubtitleStudio/models/asr/`，可同时包含 Whisper 与 Parakeet）
- 语音运行时与模型：`zimu/runtime_ocr`、`runtime_ocr129`、`runtime_asr`
- ffmpeg：`zimu/bin/ffmpeg.exe`、`zimu/bin/ffprobe.exe`（缺失时回退到 `build_exe.py` 中 `FALLBACK_FFMPEG_BIN`）
- 配置：`zimu/config.ini` 会复制到 `zimu/dist/SubtitleStudio/config.ini`；工具脚本来自 `zimu/tools/`
- 旧版目录 `models/hardsub_ocr`、`models/whisper` 会在打包时自动清理，避免重复占用体积
- `build_portable_envs.py` 末尾的 `prune()` 会裁掉 OCR 用不到的 `nvidia/cufft|cusolver|cusparse|curand`、删除 `runtime_asr` 的 nvidia 副本（由 `worker_asr.py` 复用 `runtime_ocr` 的库），并移除 `pip`、`hf_xet`。

> 中文路径兼容：当程序/模型/缓存路径包含中文时，`tools/hardsub_ocr.py` 会自动在纯 ASCII 目录（默认 `C:\ProgramData\ZimuSubtitleStudio`）创建目录联接（失败时复制）供 Paddle C++ 推理引擎读取模型，避免 `[json.exception.parse_error.101] ... empty input` 初始化失败。

构建完成后 `dist/SubtitleStudio/` 布局：

```
SubtitleStudio/
├─ SubtitleStudio.exe
├─ _internal/                 PyInstaller 运行时（含 tcl/tk、ffi、VC++ 运行库 DLL）
├─ worker_ocr.py / worker_asr.py
├─ tools/                     hardsub_ocr.py / subtitle_tools.py / subtitle_filter.py / __init__.py
├─ runtime_ocr/               Python 3.11 + PaddleOCR（CUDA 12.6）
├─ runtime_ocr129/            Python 3.11 + PaddleOCR（CUDA 12.9，新卡）
├─ runtime_asr/               Python 3.13 + faster-whisper + transformers/torch（Parakeet）
├─ models/ocr/<模型名>/       PP-OCRv6_medium（det/ + rec/）
├─ models/asr/<模型名>/       faster-whisper-large-v3、parakeet-tdt-0.6b-v3
├─ bin/ffmpeg.exe, ffprobe.exe
├─ config.ini
└─ 使用说明.txt
```

---

## 六、依赖清单与版本约束

### OCR 运行时（Python 3.11）

见 `requirements-ocr.txt`。直接依赖：

| 包 | 版本 | 备注 |
|---|---|---|
| paddlepaddle-gpu | 3.3.0 | 来自 Paddle 官方 cu126 / cu129 渠道，**不在 PyPI** |
| paddleocr | 3.7.0 | |
| paddlex | 3.7.2 | 依赖 `pandas`、`modelscope` 等，**不能删**（导入即报错） |
| av | 16.1.0 | |

### ASR 运行时（Python 3.13）

见 `requirements-asr.txt`。直接依赖：

| 包 | 版本 | 备注 |
|---|---|---|
| faster-whisper | 1.2.1 | Whisper 模型（large-v3 等） |
| ctranslate2 | 4.9.2 | 由 faster-whisper 拉取 |
| av | 16.1.0 | **固定 16.1.0**，av 17+ 移除 `metadata_errors` 参数会直接报错 |
| transformers | 5.27.1 | Parakeet 模型（`AutoModelForTDT` / `ParakeetForTDT`） |
| torch | 2.15.0 | PyPI Windows 轮子为 CPU 版（约 121 MB），用于 Parakeet 推理 |
| huggingface_hub | 2.7.0 | 先装 1.15.0，安装 transformers 后自动升级到 2.7.0；本地模型路径下 faster-whisper 1.2.1 实测正常 |
| nvidia-cublas-cu12 | 12.6.4.1 | 若运行时复用 `runtime_ocr` 的库，可移除本环境副本 |
| nvidia-cudnn-cu12 | 9.5.1.17 | 同上 |

### 打包机（Python 3.11）

见 `requirements-dev.txt`：`pyinstaller`。

### 版本坑（重要）

1. `faster-whisper 1.2.1` 只能配 `av==16.1.0`；`huggingface_hub` 1.15.0 可满足 faster-whisper，但安装
   `transformers==5.27.1` 会升级到 2.7.0（本地模型目录识别不受影响，已验证 Whisper 与 Parakeet 均正常）。
2. Windows 的 Paddle GPU 轮子只有 `cu126` / `cu129` 渠道（`cu128` 无 Windows 版）。
3. 新卡（算力 >= 10）的 OCR 运行时必须用自己配套的 cuDNN 9.9 / cuBLAS 12.9；混用 12.6 的库会推理报内核错误并回退 CPU。
4. 打包时 PyInstaller 会漏收集 Anaconda 的 `tcl86t.dll`、`tk86t.dll`、`ffi-7.dll`、`ffi-8.dll`、`ffi.dll` 以及 VC++ 运行库，`build_exe.py` 已手动补齐（漏掉会导致 `_ctypes` DLL load failed 或窗口打不开）。
5. `worker_asr.py` 通过 `os.add_dll_directory` 查找 ctranslate2 需要的 cublas/cudnn DLL；找不到会报 `cublas64_12.dll` 缺失。

---

## 七、配置说明（`config.ini`）

```ini
[model]
path=                      ; Whisper large-v3 本地目录（源码单独使用 subtitle_tools 时）
[settings]
language=auto              ; auto/zh/en/ja
output_format=srt          ; 默认输出格式
[hardsub_ocr]
device=gpu                 ; gpu / cpu / auto
models_root=models/ocr
model_dir=models/ocr/PP-OCRv6_medium   ; 界面模型下拉框默认选中的画面模型
detection_model_name=PP-OCRv6_medium_det
recognition_model_name=PP-OCRv6_medium_rec
bottom_ratio=0.4           ; 只识别画面底部 2/5
sample_interval=0.3        ; 抽帧间隔（秒）
ocr_batch_size=32
max_width=1280             ; 识别前等比缩放宽度（优先速度）
save_review_images=true
[subtitle_filter]
enabled=true
drop_single_alnum=true     ; ^[A-Za-z0-9]$ 整行删除
drop_no_letter=true        ; 只有数字/符号的行删除
repeat_char_rewrite=true   ; 仅 ASR：^(.)\1*$ -> $1——
repeat_char_replacement=$1——
min_line_score=0.45        ; 单行有效分阈值（0~1，越大越严）
min_valid_ratio=0.35       ; 行数 >= min_lines_for_ratio 时，有效行占比低于此值判无效
min_lines_for_ratio=8
max_top_ratio=0.30         ; 行数 >= min_lines_for_repeat 时，同一句占比 >= 此值判无效
min_lines_for_repeat=10
extra_drop_patterns=       ; 额外删除正则（英文逗号分隔）
```

说明：
- 字幕输出为 `<视频名>.<格式>`；若同名文件已存在则自动避让为 `<视频名>.ocr.<格式>` / `.ocr2.<格式>`（ASR 为 `.asr.<格式>`），不覆盖原字幕。
- `idx` 会同时写出同名 `.sub`（需成对使用）；`sub` 按视频真实帧率换算帧号。
- 字幕内容被判为无效时不会留下空文件，GUI 显示“❌ 空字幕”并给出原因。

---

## 八、工作进程协议（二次开发）

GUI 通过 `worker_ocr.py` / `worker_asr.py` 的子进程 stdout JSON 行通信，每行一个 JSON：

```json
{"event": "video_start", "index": 0}
{"event": "stage", "index": 0, "text": "抽帧识别 300/1440 秒"}
{"event": "info", "index": -1, "message": "设备：GPU NVIDIA GeForce RTX 3080 (sm_86)"}
{"event": "language", "index": 0, "language": "ja"}
{"event": "done", "index": 0, "srt": "E:\\video\\a.srt", "cues": 42}
{"event": "empty", "index": 0, "detail": "内容无效：全部字幕行都是无意义内容"}
{"event": "error", "index": 0, "message": "..."}
{"event": "batch_done"}
```

命令行：

```powershell
runtime_ocr\python.exe -u zimu\worker_ocr.py --videos tasks.json --lang auto --ffmpeg bin\ffmpeg.exe `
    --app-root . --format srt --model models\ocr\PP-OCRv6_medium
runtime_asr\python.exe -u zimu\worker_asr.py --videos tasks.json --lang ja --ffmpeg bin\ffmpeg.exe `
    --app-root . --format vtt --model models\asr\faster-whisper-large-v3
runtime_asr\python.exe -u zimu\worker_asr.py --videos tasks.json --lang en --ffmpeg bin\ffmpeg.exe `
    --app-root . --format srt --model models\asr\parakeet-tdt-0.6b-v3
```

`tasks.json` 为 `[{"index": 0, "path": "E:\\video\\a.mp4"}, ...]`。
语言：`auto`（默认语言，画面识别会先探测字幕语言）/ `zh` / `en` / `ja`；格式：`srt / ass / ssa / vtt / sub / idx`。
`--model` 指定模型文件夹：画面模型需含 `det/` 与 `rec/`；语音模型按文件夹内容自动选择 faster-whisper 或 transformers（Parakeet）。省略时自动使用 `app-root/models/ocr`、`models/asr` 下的第一个可用模型。

`tools/hardsub_ocr.py`、`tools/subtitle_tools.py` 也可以单独导入使用，例如：

```python
from tools.hardsub_ocr import recognize_screen_subtitles
recognize_screen_subtitles(r"E:\video", "zh", output_format="ass")
```

---

## 九、常见问题

- **exe 启动报 `DLL load failed while importing _ctypes`**：缺少 `ffi-8.dll` 等，见 `build_exe.py` 的 DLL 补齐列表。
- **识别很慢或提示回退 CPU**：检查显卡驱动是否过新/过旧、算力是否 >=10 需用 `runtime_ocr129`；状态栏会显示实际设备。
- **模型下载慢**：设置 `HF_ENDPOINT=https://hf-mirror.com`。
- **想调松/调严字幕筛选**：编辑 `config.ini` 的 `[subtitle_filter]`，无需改代码。
- **Parakeet 识别中文/日语为空或乱码**：Parakeet v3 只支持英文等 25 种欧洲语言，中文/日语视频请把“模型”切回 `faster-whisper-large-v3`。
- **想添加自己的模型**：画面模型放到 `models/ocr/新模型名/`（含 `det/`、`rec/`），语音模型放到 `models/asr/新模型名/`（Whisper 含 `model.bin`，或 transformers 模型含 `config.json` + `model.safetensors`），重启程序后即可在“模型”下拉框选择。
- **源码运行找不到 `tools`**：确认 `tools/` 与 `zimu/` 同级，或启动时传 `--app-root <含 tools 的目录>`。
