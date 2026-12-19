# -*- coding: utf-8 -*-
"""构建 AI 字幕工作台（可分发到任意 Windows 电脑，目标机无需安装 Python/模型/ffmpeg）。

用法： python build_exe.py
产物： dist\\SubtitleStudio\\ 整个文件夹拷给用户即可（建议压缩成 zip）。

所有构建依赖都直接取自 zimu 文件夹自身（迁移整个 zimu 即可在别的电脑开发/构建）：
    subtitle_studio.py / worker_ocr.py / worker_asr.py
    tools\\                     识别引擎
    runtime_ocr\\python.exe    内置 OCR 运行时（paddle，CUDA 12.6，适配绝大多数 N 卡）
    runtime_ocr129\\python.exe 内置 OCR 运行时（CUDA 12.9，适配 sm_100/120 新卡）
    runtime_asr\\python.exe    内置 ASR 运行时（faster-whisper + transformers/torch）
    models\\ocr\\<模型>\\       画面模型（每个文件夹含 det/rec）
    models\\asr\\<模型>\\       语音模型（Whisper 含 model.bin；Parakeet 含 model.safetensors）
    bin\\ffmpeg.exe / ffprobe.exe
    config.ini
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIST = HERE / "dist"
STAGE = DIST / "_app"
OUT = DIST / "SubtitleStudio"
FFMPEG_BIN = HERE / "bin"
FALLBACK_FFMPEG_BIN = Path(r"C:\Tools\Video_Tools\ffmpeg_Tools\ffmpeg-2026-06-26-git-d66e84695b-full_build\bin")
WHISPER_CACHE = Path.home() / ".cache" / "huggingface" / "hub" / "models--Systran--faster-whisper-large-v3"
# 基础分发包保留轻量模型：PP-OCRv6_medium、PP-OCRv6-Manga（仅 24MB）、
# faster-whisper-large-v3、parakeet-tdt-0.6b-ja；大体积模型由界面【下载可选模型】按需下载。
BASE_MODELS = {
    "ocr": {"PP-OCRv6_medium", "PP-OCRv6-Manga"},
    "asr": {"faster-whisper-large-v3", "parakeet-tdt-0.6b-ja"},
}
KNOWN_OPTIONAL_MODELS = {
    "ocr": set(),
    "asr": {"parakeet-tdt-0.6b-v3", "anime-whisper", "Qwen3-ASR-0.6B"},
}


def run(command: list[str]) -> None:
    print(">", " ".join(command), flush=True)
    result = subprocess.run(command)
    if result.returncode != 0:
        raise SystemExit(f"[错误] 命令失败（{result.returncode}）：{command[0]}")


def copy_tree(source: Path, target: Path) -> None:
    if target.is_dir():
        shutil.rmtree(target)
    shutil.copytree(source, target)


def sync_tree(source: Path, target: Path) -> tuple[int, int]:
    """增量同步目录：只复制新增或大小/修改时间变化的文件，避免重复拷贝数 GB 运行时。"""
    if not target.is_dir():
        copy_tree(source, target)
        return 0, 0
    copied = 0
    for root, _dirs, files in os.walk(source):
        relative = Path(root).relative_to(source)
        target_dir = target / relative
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in files:
            src = Path(root) / name
            dst = target_dir / name
            try:
                if (dst.is_file() and dst.stat().st_size == src.stat().st_size
                        and int(dst.stat().st_mtime) == int(src.stat().st_mtime)):
                    continue
                shutil.copy2(src, dst)
                copied += 1
            except OSError:
                continue
    return copied, 0


def main() -> None:
    print("[1/5] PyInstaller 打包界面（暂存到 dist\\_app）…")
    run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed",
         "--onedir", "--name", "SubtitleStudio", "--distpath", str(STAGE),
         "--workpath", str(HERE / "build"), "--specpath", str(HERE),
         str(HERE / "subtitle_studio.py")])
    staged = STAGE / "SubtitleStudio"
    if not (staged / "SubtitleStudio.exe").is_file():
        raise SystemExit(f"[错误] 未生成 {staged}")

    print("[2/5] 同步界面程序到 dist\\SubtitleStudio …")
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(staged / "SubtitleStudio.exe", OUT / "SubtitleStudio.exe")
    copy_tree(staged / "_internal", OUT / "_internal")
    for name in ("worker_ocr.py", "worker_asr.py", "download_optional_models.py"):
        shutil.copy2(HERE / name, OUT / name)
    for doc_name in ("使用说明.txt", "模型使用手册.txt"):
        doc = HERE / doc_name
        if doc.is_file():
            shutil.copy2(doc, OUT / doc_name)
    # doc\ 为进阶参考（参数、原理、模型扩展），随分发包一起提供
    doc_folder = HERE / "doc"
    if doc_folder.is_dir():
        copy_tree(doc_folder, OUT / "doc")
    tools_out = OUT / "tools"
    tools_out.mkdir(exist_ok=True)
    for name in ("__init__.py", "hardsub_ocr.py", "subtitle_tools.py", "subtitle_filter.py", "manga_ocr.py"):
        shutil.copy2(HERE / "tools" / name, tools_out / name)
    shutil.copy2(HERE / "config.ini", OUT / "config.ini")

    # Anaconda 的 tcl/tk 与 libffi DLL 不在标准搜索路径，PyInstaller 会漏打包，需要手动补齐
    internal = OUT / "_internal"
    dll_roots = [Path(sys.base_prefix) / "DLLs", Path(sys.base_prefix) / "Library" / "bin"]
    for name in ("tcl86t.dll", "tk86t.dll", "zlib1.dll", "tcl90t.dll", "tk90t.dll",
                 "ffi-7.dll", "ffi-8.dll", "ffi.dll",
                 # VC++ 运行库：干净系统（未装 VC redist）也能启动 exe 与界面
                 "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
                 "msvcp140_atomic_wait.dll", "msvcp140_codecvt_ids.dll",
                 "concrt140.dll", "vcruntime140_1.dll", "vcruntime140_threads.dll",
                 "vccorlib140.dll", "vcamp140.dll"):
        if (internal / name).exists():
            continue
        for root in dll_roots:
            source = root / name
            if source.is_file():
                shutil.copy2(source, internal / name)
                break

    print("[3/5] 复制 ffmpeg / ffprobe …")
    bin_out = OUT / "bin"
    bin_out.mkdir(exist_ok=True)
    ffmpeg_source = FFMPEG_BIN if (FFMPEG_BIN / "ffmpeg.exe").is_file() else FALLBACK_FFMPEG_BIN
    for name in ("ffmpeg.exe", "ffprobe.exe"):
        source = ffmpeg_source / name
        if source.is_file():
            shutil.copy2(source, bin_out / name)
        else:
            print(f"  [警告] 找不到 {source}")

    print("[4/5] 复制基础模型（画面 PP-OCRv6_medium / PP-OCRv6-Manga + 语音 faster-whisper-large-v3 / "
          "parakeet-tdt-0.6b-ja；大体积模型为可选下载，不打包进分发包）…")
    # 旧版目录 models/hardsub_ocr、models/whisper 已被 models/ocr、models/asr 取代，清理避免重复体积
    for obsolete in ("hardsub_ocr", "whisper"):
        old = OUT / "models" / obsolete
        if old.is_dir():
            shutil.rmtree(old)
            print(f"  已清理旧模型目录：{old.relative_to(OUT)}")
    for kind in ("ocr", "asr"):
        source_root = HERE / "models" / kind
        target_root = OUT / "models" / kind
        if not source_root.is_dir():
            print(f"  [警告] 未找到 {source_root}，请按《模型使用手册》下载模型后再打包")
            continue
        target_root.mkdir(parents=True, exist_ok=True)
        for model in sorted(source_root.iterdir()):
            if not model.is_dir():
                continue
            # 只复制真正的模型文件夹，跳过 PaddleOCR 在 models/ocr 根目录生成的缓存目录
            if kind == "ocr":
                if not ((model / "det").is_dir() and (model / "rec").is_dir()):
                    continue
            elif not any((model / marker).is_file()
                         for marker in ("model.bin", "model.safetensors", "config.json")):
                continue
            if model.name not in BASE_MODELS.get(kind, set()):
                print(f"  可选模型不打包（用户可在界面点【下载可选模型】下载）：{kind}/{model.name}")
                continue
            destination = target_root / model.name
            if destination.is_dir() and any(destination.iterdir()):
                print(f"  已有模型，跳过：{kind}/{model.name}")
                continue
            copy_tree(model, destination)
            print(f"  已复制模型：{kind}/{model.name}")
    # 清理旧构建残留的可选模型，确保基础分发包体积不膨胀
    for kind, names in KNOWN_OPTIONAL_MODELS.items():
        for name in names:
            stale = OUT / "models" / kind / name
            if stale.is_dir():
                shutil.rmtree(stale)
                print(f"  已从分发包移除可选模型：{kind}/{name}")
    # 旧版兼容：若源码目录没有 Whisper 模型，则尝试从 HuggingFace 缓存补齐
    whisper_dst = OUT / "models" / "asr" / "faster-whisper-large-v3"
    if not (whisper_dst / "model.bin").is_file() and WHISPER_CACHE.is_dir():
        snapshots = sorted((WHISPER_CACHE / "snapshots").iterdir(), reverse=True)
        for snapshot in snapshots:
            if (snapshot / "model.bin").is_file():
                copy_tree(snapshot, whisper_dst)
                break
        if not (whisper_dst / "model.bin").is_file():
            print("  [警告] 未找到 Whisper 模型，语音识别将需要联网下载")

    print("[5/5] 同步便携运行时（从 zimu 根目录增量同步到 dist\\SubtitleStudio）…")
    missing = []
    for name in ("runtime_ocr", "runtime_ocr129", "runtime_asr"):
        source = HERE / name
        destination = OUT / name
        if not (source / "python.exe").is_file():
            missing.append(name)
            continue
        if not (destination / "python.exe").is_file():
            print(f"  首次复制运行时：{name}")
        copied, _ = sync_tree(source, destination)
        if copied:
            print(f"  已同步运行时：{name}（更新 {copied} 个文件）")
        else:
            print(f"  运行时已是最新：{name}")
    if missing:
        print(f"  [警告] 缺少 {missing}，请先运行 python build_portable_envs.py")
    else:
        print("  内置运行时齐全（老卡 CUDA 12.6 / 新卡 CUDA 12.9 / 语音，目标机器无需安装 Python）")

    config = OUT / "app_config.json"
    if config.is_file():
        config.unlink()

    size = sum(path.stat().st_size for path in OUT.rglob("*") if path.is_file())
    print(f"\n构建完成：{OUT / 'SubtitleStudio.exe'}（总计 {size / 1024 ** 3:.1f} GB）")


if __name__ == "__main__":
    main()
