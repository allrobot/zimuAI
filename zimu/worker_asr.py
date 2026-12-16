# -*- coding: utf-8 -*-
"""语音字幕识别工作进程（批量）：一次加载 Whisper 模型，处理一批视频。

依赖：faster-whisper（建议独立 Python 环境，避免与 Paddle 的 CUDA 库冲突）。

用法:
    python worker_asr.py --videos <任务JSON> --lang auto|zh|en|ja --ffmpeg <ffmpeg路径> [--model <模型目录或名称>]

任务 JSON: [{"index": 0, "path": "D:/a.mp4"}, ...]

标准输出为 JSON 事件（每行一条，UTF-8）：
    {"event": "info", "message": "..."}
    {"event": "video_start", "index": 0}
    {"event": "done", "index": 0, "srt": "...", "cues": 42}
    {"event": "empty", "index": 0}
    {"event": "error", "index": 0, "message": "..."}
    {"event": "batch_done"}
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DEFAULT_MODEL = "Systran/faster-whisper-large-v3"


def emit(**payload) -> None:
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def add_cuda_dll_dirs(app_root: str = "") -> None:
    """把可用的 cuBLAS/cuDNN 目录加入 DLL 搜索路径。

    ctranslate2 在 Windows 上不会自动查找 pip 安装的 nvidia 库目录，
    若系统没有全局 CUDA，就会报 cublas64_12.dll not found。
    便携版为了省体积只在 runtime_ocr 里保留一份 nvidia 库，这里一并搜索。
    """
    import site
    import sysconfig

    roots = set()
    try:
        roots.update(site.getsitepackages())
    except Exception:
        pass
    try:
        roots.add(sysconfig.get_paths()["purelib"])
    except Exception:
        pass
    shared = Path(app_root or Path(__file__).resolve().parent)
    roots.add(str(shared / "runtime_ocr" / "Lib" / "site-packages"))
    for root in roots:
        for sub in ("nvidia/cublas/bin", "nvidia/cudnn/bin"):
            folder = Path(root) / sub
            if folder.is_dir():
                try:
                    os.add_dll_directory(str(folder))
                except (AttributeError, OSError):
                    pass
                os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")


def resolve_model(explicit: str, app_root: str = "") -> str:
    """优先使用显式路径/名称，其次使用程序目录内置模型，最后查本机 HuggingFace 缓存。"""
    if explicit:
        return explicit
    env_model = os.environ.get("WHISPER_MODEL", "").strip()
    if env_model:
        return env_model
    if app_root:
        bundled = Path(app_root) / "models" / "whisper"
        if bundled.is_dir():
            for candidate in sorted(bundled.iterdir()):
                if (candidate / "model.bin").is_file():
                    return str(candidate)
    cache = Path.home() / ".cache" / "huggingface" / "hub"
    for name in ("models--Systran--faster-whisper-large-v3", "models--Systran--faster-whisper-medium"):
        snapshots = cache / name / "snapshots"
        if snapshots.is_dir():
            for snapshot in sorted(snapshots.iterdir(), reverse=True):
                if (snapshot / "model.bin").is_file():
                    return str(snapshot)
    return DEFAULT_MODEL


def format_timestamp(seconds: float) -> str:
    milliseconds = max(0, int(round(seconds * 1000)))
    hours, rest = divmod(milliseconds, 3600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, millis = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def write_srt(cues: list[tuple[float, float, str]], path: Path) -> None:
    lines = []
    for index, (start, end, text) in enumerate(cues, 1):
        lines.append(str(index))
        lines.append(f"{format_timestamp(start)} --> {format_timestamp(end)}")
        lines.append(text)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def detect_fps(video: Path, ffmpeg: str) -> float:
    """读取视频帧率（sub/idx 需要），失败时按 25 fps。"""
    probe = Path(ffmpeg).with_name("ffprobe.exe")
    exe = str(probe) if probe.is_file() else "ffprobe"
    try:
        result = subprocess.run([exe, "-v", "error", "-select_streams", "v:0",
                                 "-show_entries", "stream=r_frame_rate", "-of", "json", str(video)],
                                capture_output=True, text=True, encoding="utf-8", errors="replace",
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode == 0:
            value = json.loads(result.stdout)["streams"][0]["r_frame_rate"]
            number, _, denom = value.partition("/")
            fps = float(number) / float(denom or 1)
            if fps > 0:
                return fps
    except Exception:  # noqa: BLE001
        pass
    return 25.0


def write_subtitle(cues: list[tuple[float, float, str]], path: Path, fmt: str,
                   ffmpeg: str, video: Path, app_root: str) -> None:
    """按界面选择的格式写字幕（srt 直接写，其余交给 tools.subtitle_tools）。"""
    if fmt == "srt":
        write_srt(cues, path)
        return
    root = Path(app_root) if app_root else Path(__file__).resolve().parent
    for candidate in (root, root.parent):
        if (candidate / "tools" / "subtitle_tools.py").is_file():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            break
    from tools.subtitle_tools import SubtitleSegment, generate_output
    segments = [SubtitleSegment(start=start, end=end, text=text) for start, end, text in cues]
    fps = detect_fps(video, ffmpeg) if fmt in ("sub", "idx") else 25.0
    if not generate_output(segments, str(path), fmt, fps):
        raise RuntimeError(f"{fmt.upper()} 字幕写入失败")


def extract_audio(ffmpeg: str, video: Path, target: Path) -> None:
    command = [ffmpeg, "-hide_banner", "-nostdin", "-y", "-i", str(video),
               "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(target)]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg 提取音频失败：{(result.stderr or '').strip().splitlines()[-3:]}")


def main() -> int:
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", required=True, help="任务 JSON 路径")
    parser.add_argument("--lang", default="auto")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--model", default="")
    parser.add_argument("--app-root", default="", help="程序目录（用于查找内置模型）")
    parser.add_argument("--format", default="srt",
                        choices=["srt", "ass", "ssa", "vtt", "sub", "idx"])
    args = parser.parse_args()
    add_cuda_dll_dirs(args.app_root)

    # 让 tools 包可导入：app_root 是打包目录，源码运行时退回 zimu 的上一级
    for candidate in (Path(args.app_root) if args.app_root else None,
                      Path(__file__).resolve().parent.parent):
        if candidate and (candidate / "tools" / "subtitle_filter.py").is_file():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            app_root = candidate
            break
    else:
        app_root = Path(args.app_root) if args.app_root else Path(__file__).resolve().parent.parent

    ffmpeg = args.ffmpeg or "ffmpeg"
    if os.sep in ffmpeg or "/" in ffmpeg:
        if not Path(ffmpeg).is_file():
            emit(event="error", index=-1, message=f"ffmpeg 路径无效：{ffmpeg}")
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
        from faster_whisper import WhisperModel
    except Exception as exc:  # noqa: BLE001
        emit(event="error", index=-1, message=f"未安装 faster-whisper：{exc}")
        return 2

    language = None if args.lang in ("auto", "", "默认语言") else args.lang
    model_path = resolve_model(args.model, args.app_root)
    emit(event="info", index=-1, message=f"模型：{model_path}")
    from tools.subtitle_filter import load_filter_config
    from tools.subtitle_tools import SubtitleSegment
    filter_config = load_filter_config(app_root / "config.ini")

    model = None
    last_error = None
    # 依次降级：新卡 float16 → 老卡 int8_float16 → 极老卡 int8 → CPU
    for device, compute_type in (("cuda", "float16"), ("cuda", "int8_float16"),
                                 ("cuda", "int8"), ("cpu", "int8")):
        try:
            model = WhisperModel(model_path, device=device, compute_type=compute_type)
            emit(event="info", index=-1, message=f"设备：{device}（{compute_type}）")
            break
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            model = None
    if model is None:
        emit(event="error", index=-1, message=f"加载 Whisper 模型失败：{last_error}")
        return 1
    model_device = device

    for job in jobs:
        index = int(job.get("index", 0))
        video = Path(job["path"])
        emit(event="video_start", index=index)
        if not video.is_file():
            emit(event="error", index=index, message=f"视频不存在：{video}")
            continue
        cues = None
        for attempt in range(2):
            try:
                with tempfile.TemporaryDirectory(prefix="zimu_asr_") as temp_dir:
                    emit(event="stage", index=index, text="提取音频")
                    audio_path = Path(temp_dir) / "audio.wav"
                    extract_audio(ffmpeg, video, audio_path)
                    segments, info = model.transcribe(str(audio_path), language=language,
                                                      vad_filter=True, beam_size=5)
                    cues = []
                    duration = float(getattr(info, "duration", 0.0) or 0.0)
                    last_report = 0.0
                    for segment in segments:
                        text = (segment.text or "").strip()
                        if text:
                            cues.append((float(segment.start), float(segment.end), text))
                        now = time.time()
                        if duration > 0 and now - last_report > 2:
                            last_report = now
                            percent = min(99, int(float(segment.end) / duration * 100))
                            emit(event="stage", index=index, text=f"识别语音 {percent}%")
                break
            except Exception as exc:  # noqa: BLE001
                lowered = str(exc).lower()
                gpu_error = any(key in lowered for key in ("cuda", "cudnn", "kernel image", "cublas"))
                if attempt == 0 and model_device == "cuda" and gpu_error:
                    # 显卡算力不受支持等运行期错误：整体改用 CPU 重载模型后重试本条
                    emit(event="info", index=-1, message=f"GPU 运行出错，已改用 CPU 重试：{exc}")
                    try:
                        model = WhisperModel(model_path, device="cpu", compute_type="int8")
                        model_device = "cpu"
                        emit(event="info", index=-1, message="设备：cpu（int8）")
                        continue
                    except Exception as reload_exc:  # noqa: BLE001
                        emit(event="error", index=index, message=f"语音识别失败：{exc}（CPU 兜底也失败：{reload_exc}）")
                        break
                emit(event="error", index=index, message=f"语音识别失败：{exc}")
                break
        if cues is None:
            continue

        if not cues:
            emit(event="empty", index=index)
            continue
        # 正则清洗 + 逐行/逐句投票：删掉 “a”“7” 之类，纯重复行改写为 “啊——”，整份无意义则判无效
        from tools.subtitle_filter import FilterConfig, clean_segments
        cues, filter_stats, filter_verdict = clean_segments(
            [SubtitleSegment(start=start, end=end, text=text) for start, end, text in cues],
            "asr", filter_config or FilterConfig())
        if filter_stats["removed"] or filter_stats["rewritten"]:
            emit(event="info", index=index,
                 message=f"筛选：删除 {filter_stats['removed']} 行，改写 {filter_stats['rewritten']} 行")
        if not filter_verdict["valid"]:
            emit(event="stage", index=index, text="内容无效，跳过写入")
            emit(event="empty", index=index, detail=f"内容无效：{filter_verdict['reason']}")
            continue
        cues = [(segment.start, segment.end, segment.text) for segment in cues]
        emit(event="stage", index=index, text="写入字幕")
        target = video.with_name(f"{video.stem}.{args.format}")
        if target.exists():
            for number in range(1, 1000):
                suffix = ".asr" if number == 1 else f".asr{number}"
                candidate = video.with_name(f"{video.stem}{suffix}.{args.format}")
                if not candidate.exists():
                    target = candidate
                    break
        write_subtitle(cues, target, args.format, ffmpeg, video, args.app_root)
        if target.stat().st_size == 0:
            target.unlink(missing_ok=True)
            emit(event="empty", index=index)
            continue
        emit(event="done", index=index, srt=str(target), cues=len(cues))

    emit(event="batch_done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
