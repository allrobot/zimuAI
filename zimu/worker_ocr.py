# -*- coding: utf-8 -*-
"""画面硬字幕识别工作进程（批量）：一次加载模型，处理一批视频。

用法:
    python worker_ocr.py --videos <任务JSON> --lang auto|zh|en|ja --ffmpeg <ffmpeg路径> [--app-root <含 tools 的目录>]

任务 JSON: [{"index": 0, "path": "D:/a.mp4"}, ...]

标准输出为 JSON 事件（每行一条，UTF-8），index 与任务 JSON 对应：
    {"event": "video_start", "index": 0}
    {"event": "language", "index": 0, "language": "zh"}
    {"event": "done", "index": 0, "srt": "...", "cues": 120}
    {"event": "empty", "index": 0}
    {"event": "error", "index": 0, "message": "..."}
    {"event": "batch_done"}
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def emit(**payload) -> None:
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def locate_app_root(hint: str) -> Path:
    candidates = [Path(hint)] if hint else []
    here = Path(__file__).resolve().parent
    candidates += [here, here.parent]
    for candidate in candidates:
        if (candidate / "tools" / "hardsub_ocr.py").is_file():
            return candidate
    emit(event="error", index=-1, message="找不到 tools/hardsub_ocr.py，请把 tools 目录放在程序目录下")
    sys.exit(2)


def add_cuda_dll_dirs(app_root: str = "") -> None:
    """把随包的 cuDNN / cuBLAS 目录加入 DLL 搜索路径。

    优先用当前解释器自带的 nvidia 包；runtime_ocr129 的新驱动版本必须用自己那份
    （cuDNN 9.9 / cuBLAS 12.9），只有在自己没有时才回退到 runtime_ocr 的共享副本。
    """
    dirs: list[str] = []
    own = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if own.is_dir():
        dirs = [str(path) for path in own.glob("*/bin") if path.is_dir()]
    if not dirs:
        roots = [Path(app_root)] if app_root else []
        here = Path(__file__).resolve().parent
        roots += [here, here.parent]
        for root in roots:
            for env_name in ("runtime_ocr", "runtime_ocr129"):
                site = root / env_name / "Lib" / "site-packages" / "nvidia"
                if site.is_dir():
                    dirs += [str(path) for path in site.glob("*/bin") if path.is_dir()]
            if dirs:
                break
    if not dirs:
        return
    os.environ["PATH"] = os.pathsep.join(dirs) + os.pathsep + os.environ.get("PATH", "")
    for directory in dirs:
        try:
            os.add_dll_directory(directory)
        except OSError:
            pass


def resolve_output_path(video: Path, fmt: str) -> Path:
    """按所选格式决定输出名；同名已存在时自动加 .ocr / .ocr2 后缀，绝不覆盖。"""
    target = video.with_name(f"{video.stem}.{fmt}")
    if not target.exists():
        return target
    for number in range(1, 1000):
        suffix = ".ocr" if number == 1 else f".ocr{number}"
        candidate = video.with_name(f"{video.stem}{suffix}.{fmt}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"同名 {fmt} 字幕过多，无法为 {video.name} 选择输出名")


def process_one(engine, video: Path, index: int, requested: str, language_from_filename,
                output_format: str, temp_dir, filter_config=None,
                layout: str = "avoid") -> tuple[str, str, int]:
    """返回 (状态, 说明, 条数)。"""
    if not video.is_file():
        return "error", f"视频不存在：{video}", 0
    language = requested
    if requested == "auto":
        emit(event="stage", index=index, text="判断字幕语言")
        language = engine.probe_language(video) or language_from_filename(video.stem) or "zh"
        engine.language = language
        emit(event="language", index=index, language=language)

    # 阶段进度节流：同一文案 3 秒内只发一次，避免刷屏
    throttle = {"time": 0.0, "text": ""}

    def progress(text: str) -> None:
        now = time.time()
        if text == throttle["text"] and now - throttle["time"] < 3:
            return
        throttle["time"], throttle["text"] = now, text
        emit(event="stage", index=index, text=text)

    segments, _details, review_images = engine.recognize(video, progress=progress)
    # 正则清洗 + 逐行/逐句投票：删掉 “a”“7” 之类，整份无意义时判定为无效
    from tools.subtitle_filter import FilterConfig, clean_segments
    segments, filter_stats, filter_verdict = clean_segments(
        segments, "ocr", filter_config or FilterConfig())
    if not filter_verdict["valid"]:
        emit(event="stage", index=index, text="内容无效，跳过写入")
        return "empty", f"内容无效：{filter_verdict['reason']}", 0
    if filter_stats["removed"]:
        emit(event="info", index=index,
             message=f"筛选删除 {filter_stats['removed']} 行无意义内容")
    from tools.subtitle_filter import dedup_ocr_segments
    segments, dedup_stats = dedup_ocr_segments(segments)
    if dedup_stats["merged"] or dedup_stats["removed"] or dedup_stats["corrected"]:
        emit(event="info", index=index,
             message=f"画面文字整理：合并重复 {dedup_stats['merged']} 条，"
                     f"纠错 {dedup_stats['corrected']} 条，删除 {dedup_stats['removed']} 条")
    emit(event="stage", index=index, text="写入字幕")
    from tools.subtitle_tools import detect_fps, detect_video_size, generate_output
    target = resolve_output_path(video, output_format)
    fps = 25.0
    if output_format in ("sub", "idx"):
        try:
            fps = detect_fps(str(video)) or 25.0
        except Exception:  # noqa: BLE001
            fps = 25.0
    video_size = None
    if output_format in ("ass", "ssa"):
        try:
            video_size = detect_video_size(str(video))
        except Exception:  # noqa: BLE001
            video_size = None
    if output_format == "idx":
        # idx 与同名 sub 成对出现，直接写最终名（改名会让索引里的文件名对不上）
        if not generate_output(segments, str(target), output_format, fps, layout,
                               video_size=video_size):
            raise RuntimeError("IDX 写入失败")
    else:
        temporary = target.with_name(target.name + ".tmp")
        if not generate_output(segments, str(temporary), output_format, fps, layout,
                               video_size=video_size):
            raise RuntimeError(f"{output_format.upper()} 写入失败")
        os.replace(temporary, target)
    if target.stat().st_size == 0 or not segments:
        target.unlink(missing_ok=True)
        return "empty", "", 0
    tag = hashlib.sha1(str(video).casefold().encode("utf-8")).hexdigest()[:8]
    review_dir = temp_dir / f"{video.stem}.{language}.{tag}.ocr_review"
    for segment_id, content in review_images:
        review_dir.mkdir(parents=True, exist_ok=True)
        (review_dir / f"segment_{segment_id:04d}.jpg").write_bytes(content)
    return "done", target.name, len(segments)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", required=True, help="任务 JSON 路径")
    parser.add_argument("--lang", default="auto")
    parser.add_argument("--ffmpeg", default="")
    parser.add_argument("--app-root", default="")
    parser.add_argument("--model", default="", help="画面模型文件夹（含 det/rec 子目录）")
    parser.add_argument("--format", default="ass",
                        choices=["ass", "srt", "ssa", "vtt", "sub", "idx"])
    parser.add_argument("--layout", default="avoid", choices=["follow", "avoid", "bottom"],
                        help="ASS 字幕布局：follow=跟随原文字位置 / avoid=避让原文字框 / bottom=底部居中")
    args = parser.parse_args()

    if args.ffmpeg:
        ffmpeg = Path(args.ffmpeg)
        if not ffmpeg.is_file():
            emit(event="error", index=-1, message=f"ffmpeg 路径无效：{ffmpeg}")
            return 2
        os.environ["PATH"] = str(ffmpeg.parent) + os.pathsep + os.environ.get("PATH", "")

    root = locate_app_root(args.app_root)
    add_cuda_dll_dirs(args.app_root)
    sys.path.insert(0, str(root))
    try:
        from tools.hardsub_ocr import (HardSubtitleOCR, load_ocr_config, parse_language,
                                       _language_from_filename, _subtitle_temp_dir, check_ffmpeg)
    except Exception as exc:  # noqa: BLE001
        emit(event="error", index=-1, message=f"加载识别引擎失败：{exc}")
        return 2
    if not check_ffmpeg():
        emit(event="error", index=-1, message="未找到可用的 ffmpeg，请在界面中选择 ffmpeg.exe")
        return 2

    try:
        jobs = json.loads(Path(args.videos).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        emit(event="error", index=-1, message=f"任务文件读取失败：{exc}")
        return 2
    if not jobs:
        emit(event="batch_done")
        return 0

    try:
        requested = parse_language(args.lang)
        config = load_ocr_config()
        if args.model:
            model_dir = Path(args.model)
            det = model_dir / "det"
            rec = model_dir / "rec"
            if not (model_dir.is_dir() and det.is_dir() and rec.is_dir()):
                emit(event="error", index=-1,
                     message=f"画面模型文件夹无效（需要包含 det/ 与 rec/）：{model_dir}")
                return 2
            config.model_dir = str(model_dir)
            # 显式指定了模型目录，不再回退到 config.ini 里可能存在的单个 det/rec 路径
            config.detection_model_dir = ""
            config.recognition_model_dir = ""
        engine = HardSubtitleOCR(config, "any" if requested == "auto" else requested)
        temp_dir = _subtitle_temp_dir()
    except Exception as exc:  # noqa: BLE001
        emit(event="error", index=-1, message=f"初始化识别引擎失败：{exc}")
        return 2
    emit(event="info", index=-1,
         message=f"模型：{config.model_dir or config.detection_model_name}")
    emit(event="info", index=-1,
         message=getattr(engine, "device_note", "") or f"设备：{getattr(engine, 'device_label', engine.device)}")
    from tools.subtitle_filter import load_filter_config
    filter_config = load_filter_config(root / "config.ini")

    for job in jobs:
        index = int(job.get("index", 0))
        video = Path(job["path"])
        emit(event="video_start", index=index)
        try:
            status, detail, cues = process_one(engine, video, index, requested, _language_from_filename,
                                               args.format, temp_dir, filter_config, args.layout)
            if status == "done":
                emit(event="done", index=index, srt=detail, cues=cues)
            elif status == "empty":
                emit(event="empty", index=index, detail=detail)
            else:
                emit(event="error", index=index, message=detail)
        except Exception as exc:  # noqa: BLE001
            emit(event="error", index=index, message=str(exc))
    emit(event="batch_done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
