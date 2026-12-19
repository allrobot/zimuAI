# zimuAI — AI 字幕工作台

Windows 桌面字幕生成工具：识别视频画面文字（默认 PP-OCRv6-Manga 整帧扫描任意位置/字号，支持艺术字与竖排多列）或语音对白（默认 faster-whisper large-v3，也支持 Parakeet 等），输出字幕；**默认格式为 ASS**，画面字幕默认避让原文字框（也可跟随原位置或底部居中），语音字幕底部居中白字黑描边。支持打包成免安装版（目标机无需 Python、CUDA、ffmpeg、模型）。

## 使用说明

AI 字幕工作台 · 使用说明
================================================================

一、功能
  1. 画面字幕识别：识别视频画面中任意位置、任意字号的文字（含艺术字、竖排、多气泡），输出 ASS。
  2. 语音字幕识别：识别视频对白，输出 ASS；内置日语专用与多语言模型。
  3. 字幕排版：避让原文字框（默认）/ 覆盖原文字位置 / 底部居中；字幕格式默认 ASS，
     也可选 srt / ssa / vtt / sub / idx。
  4. 自动整理：合并重复字幕、清理识别幻觉、过滤台标/水印等误检，不写空字幕。
  5. 翻译字幕入口：右下角【翻译字幕】打开常用字幕翻译工具网站。

二、运行要求
  · Windows 10/11 64 位；解压整个文件夹后双击 SubtitleStudio.exe 运行
    （源码版运行 python subtitle_studio.py）。
  · 建议使用 NVIDIA 显卡；显卡不可用时程序会自动改用 CPU 继续识别（速度较慢）。

三、使用步骤
  1. 把视频文件或视频文件夹拖入窗口（或点“选择文件夹 / 选择视频”）。
     手动删除或新增了视频同目录下的字幕文件后，可点“刷新列表”按磁盘实际状态同步。
  2. 选择“默认语言”：多语言模型默认自动判断；日语专用模型只显示“日语”。
  3. 选择“默认字幕格式”：默认 ass。
  4. 画面识别选“字幕布局”，语音识别选“默认静音区间检测”（默认 TEN VAD）。
  5. 选择“模型”：画面默认 PP-OCRv6-Manga，语音默认 faster-whisper-large-v3。
     需要其它模型时点【下载可选模型】，下载完成后点【刷新模型】即可选择。
  6. 点击“开始处理”。字幕与视频保存在同一目录：<视频名>.<格式>。
  7. 右下角【翻译字幕】可打开 AiNiee / GalTransl / LinguaGacha / DreamSavior 等翻译工具网站。

四、功能说明
  · 画面字幕：整帧扫描任意位置文字，同一帧的多个气泡分别按原位输出；
    竖排多列按从右到左的阅读顺序还原，保持原换行与列数，放不下时只逐级缩小字号。
  · 字幕布局：
      - 避让原文字框（默认）：在原文字框附近找空位，横排先上下、竖排先左右，
        不遮挡其它文字框和已排字幕，不超出画面；
      - 覆盖原文字位置：直接盖在原字幕上，自动加半透明模糊暗底与加粗描边防止重影；
      - 底部居中：输出常规底部字幕。
  · 语音字幕：底部居中、白字黑描边；按所选 VAD 裁掉开头/末尾静音，避免拖到下一句。
  · 误检与整理：自动过滤整段静止的台标/招牌、角标、过小文字和纯符号；
    合并重复/断裂字幕，清理重复幻觉，保证最短显示时长。
  · 画面适配：ASS 画布按视频真实分辨率（含旋转信息）建立，横屏、竖屏、方屏均正常。

五、常见问题
  · 双击没反应 / 被杀毒拦截：确认已解压运行；添加杀软信任。
  · 提示缺少识别环境：确认 runtime_ocr、runtime_ocr129、runtime_asr 与程序同目录。
  · 提示内置 ffmpeg 缺失：确认 bin\ffmpeg.exe 存在（被隔离时重新解压）。
  · 竖排 / 贴边字幕识别不到：选 PP-OCRv6-Manga 或 PP-OCRv6_medium，保持 scan_scope=full。
  · 整帧扫描把店招、海报也识别出来：把 config.ini 的 scan_scope 改为 bottom，
    或适当调高 min_confidence。
  · 想加新模型：点【模型手册】查看目录要求，放好后点【刷新模型】。
  · 下载可选模型失败：检查网络或尝试开启/关闭 VPN；已下载文件会保留，可断点续传。

六、打包版目录结构（三个 runtime 文件夹缺一不可）
  SubtitleStudio.exe              主程序（源码为 subtitle_studio.py）
  worker_ocr.py / worker_asr.py   画面 / 语音识别工作进程
  download_optional_models.py     可选模型下载脚本
  tools\                          识别引擎代码
  runtime_ocr\ runtime_ocr129\ runtime_asr\   内置运行环境
  models\ocr\ models\asr\         画面 / 语音模型
  bin\ffmpeg.exe                  视频 / 音频处理（含 ffprobe.exe）
  config.ini                      识别参数、语言映射、筛选规则
  doc\                            参数与原理详解（进阶查阅）
  使用说明.txt / 模型使用手册.txt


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
