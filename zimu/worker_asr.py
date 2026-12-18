# -*- coding: utf-8 -*-
"""语音字幕识别工作进程（批量）：一次加载模型，处理一批视频。

支持两类模型（按 --model 指定的文件夹自动识别）：
- Whisper：faster-whisper，模型文件夹含 model.bin（建议独立 Python 环境，避免与 Paddle 的 CUDA 库冲突）。
- Parakeet：transformers（AutoModelForTDT），模型文件夹含 config.json + model.safetensors，
  如 nvidia/parakeet-tdt-0.6b-v3（仅支持英文等欧洲语言，不支持中文/日语）。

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
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DEFAULT_MODEL = "Systran/faster-whisper-large-v3"
SENTENCE_ENDINGS = (".", "!", "?", "…", "。", "！", "？")
CLAUSE_ENDINGS = (",", "，", ";", "；", ":", "：")
PARAKEET_UNSUPPORTED_LANGUAGES = {"zh", "ja"}
# Parakeet 单段最长处理时长（秒）：过长时在静音点切段，避免显存/内存和位置编码溢出
PARAKEET_CHUNK_SECONDS = 110.0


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


def detect_engine(model_path: str) -> str:
    """根据模型文件夹内容判断推理引擎：whisper（faster-whisper）或 parakeet（transformers）。"""
    path = Path(model_path)
    if path.is_dir():
        config_file = path / "config.json"
        if config_file.is_file():
            try:
                config = json.loads(config_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                config = {}
            model_type = str(config.get("model_type", "")).lower()
            architectures = [str(item).lower() for item in (config.get("architectures") or [])]
            if "parakeet" in model_type or any("parakeet" in item for item in architectures):
                return "parakeet"
        if (path / "model.bin").is_file():
            return "whisper"
        if (path / "model.safetensors").is_file():
            return "parakeet"
    if "parakeet" in str(model_path).lower():
        return "parakeet"
    return "whisper"


def resolve_model(explicit: str, app_root: str = "") -> str:
    """优先使用显式路径/名称，其次使用程序目录内置模型（models/asr），最后查本机 HuggingFace 缓存。"""
    if explicit:
        return explicit
    env_model = os.environ.get("WHISPER_MODEL", "").strip()
    if env_model:
        return env_model
    if app_root:
        for folder in ("asr", "whisper"):
            bundled = Path(app_root) / "models" / folder
            if not bundled.is_dir():
                continue
            for candidate in sorted(bundled.iterdir()):
                if not candidate.is_dir():
                    continue
                if any((candidate / marker).is_file()
                       for marker in ("model.bin", "model.safetensors")):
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


def load_parakeet(model_path: str, force_cpu: bool = False):
    """加载 transformers Parakeet 模型，返回 (processor, model, device)。"""
    import torch
    from transformers import AutoModelForTDT, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForTDT.from_pretrained(model_path)
    device = "cpu" if force_cpu or not torch.cuda.is_available() else "cuda"
    model.to(device)
    model.eval()
    return processor, model, device


def read_wav_audio(path: Path):
    """读取 16k 单声道 PCM WAV，返回 float32 numpy 数组（[-1, 1]）。"""
    import wave

    import numpy as np

    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    if width != 2:
        raise RuntimeError(f"仅支持 16 bit PCM 音频（当前 {width * 8} bit）")
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != 16000:
        count = max(1, int(round(len(audio) * 16000 / rate)))
        audio = np.interp(np.linspace(0, len(audio) - 1, count), np.arange(len(audio)),
                          audio).astype(np.float32)
    return audio


def _energy_speech_spans(audio, sample_rate: int = 16000) -> list[tuple[float, float]]:
    """回退方案：按 20ms 帧 RMS 能量找语音区间。"""
    import numpy as np

    step = max(1, int(0.02 * sample_rate))
    usable = len(audio) // step * step
    if usable <= 0:
        return []
    frames = audio[:usable].reshape(-1, step)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    floor = float(np.percentile(rms, 10))
    peak = float(np.percentile(rms, 95))
    threshold = max(0.003, floor + max(peak - floor, 0.01) * 0.08)
    active = rms >= threshold
    step_seconds = step / sample_rate
    spans = []
    start = None
    for index, is_active in enumerate(active):
        if is_active and start is None:
            start = index
        elif not is_active and start is not None:
            spans.append((start * step_seconds, index * step_seconds))
            start = None
    if start is not None:
        spans.append((start * step_seconds, len(active) * step_seconds))
    return spans


def _speech_spans(audio, sample_rate: int = 16000) -> tuple[list[tuple[float, float]], bool]:
    """优先使用 faster-whisper 随包的 Silero VAD（抗音乐/噪声更强），失败时回退能量检测。"""
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
        options = VadOptions(
            threshold=0.45,
            neg_threshold=0.28,
            min_speech_duration_ms=80,
            min_silence_duration_ms=180,
            speech_pad_ms=60,
        )
        chunks = get_speech_timestamps(audio, vad_options=options, sampling_rate=sample_rate)
        spans = [
            (float(item["start"]) / sample_rate, float(item["end"]) / sample_rate)
            for item in chunks
            if item.get("end", 0) > item.get("start", 0)
        ]
        if spans:
            return spans, True
    except Exception:  # noqa: BLE001 无 faster-whisper/ONNX 或模型加载失败时走能量兜底
        pass
    return _energy_speech_spans(audio, sample_rate), False


def trim_cues_to_speech(cues: list[tuple[float, float, str]], audio,
                        sample_rate: int = 16000) -> list[tuple[float, float, str]]:
    """通用兜底：按语音活动区间裁掉字幕末尾拖进静音段的时间。

    优先用 Silero VAD（抗背景音乐/噪声），不可用时退化为能量检测；
    不依赖具体 ASR 模型的时间戳行为；只裁剪明显落在静音里的尾部（>=0.30 秒），
    保留 0.12~0.18 秒余量，避免切断尾音，也不会改动本来正常的字幕。
    """
    if not cues or audio is None or len(audio) == 0:
        return cues
    spans, used_vad = _speech_spans(audio, sample_rate)
    if not spans:
        return cues
    pad = 0.12 if used_vad else 0.18
    trimmed_cues = []
    for start, end, text in cues:
        speech_end = start
        for span_start, span_end in spans:
            overlap = min(end, span_end) - max(start, span_start)
            # 忽略只在句尾擦到一点点的人声段（通常是下一句起点），避免把拖尾误判成语音
            if overlap >= 0.12:
                speech_end = max(speech_end, min(end, span_end))
        if speech_end > start:
            trimmed_end = min(end, speech_end + pad)
            if end - trimmed_end >= 0.30 and trimmed_end - start >= 0.15:
                end = trimmed_end
        trimmed_cues.append((start, end, text))
    return trimmed_cues


def split_audio(audio, sample_rate: int = 16000, max_seconds: float = PARAKEET_CHUNK_SECONDS):
    """长音频切段：优先在静音处下刀，返回 [(起始偏移秒, 片段数组)]。"""
    import numpy as np

    total = len(audio)
    limit = int(max_seconds * sample_rate)
    if total <= limit:
        return [(0.0, audio)]
    window = int(0.05 * sample_rate)
    chunks = []
    start = 0
    while start < total:
        if total - start <= limit:
            chunks.append((start / sample_rate, audio[start:]))
            break
        cut = start + limit
        search_start = max(start + int(20 * sample_rate), cut - int(3 * sample_rate))
        best_position, best_energy = cut, None
        for position in range(search_start, cut - window + 1, window):
            fragment = audio[position:position + window]
            energy = float(np.dot(fragment, fragment))
            if best_energy is None or energy < best_energy:
                best_energy, best_position = energy, position + window // 2
        chunks.append((start / sample_rate, audio[start:best_position]))
        start = best_position
    return chunks


def tokens_to_cues(tokens: list[dict]) -> list[tuple[float, float, str]]:
    """把 Parakeet 的 token 级时间戳按停顿/标点/长度合并成字幕条。"""
    groups: list[list[tuple[float, float, str]]] = []
    current: list[tuple[float, float, str]] = []

    def current_text(items) -> str:
        return re.sub(r"\s+", " ", "".join(item[2] for item in items)).strip()

    for token in tokens:
        text = token["text"]
        if current:
            prev_end = current[-1][1]
            gap = token["start"] - prev_end
            duration = prev_end - current[0][0]
            joined = current_text(current)
            if (gap >= 0.6 or duration >= 6.5 or len(joined) >= 80
                    or joined.endswith(SENTENCE_ENDINGS)
                    or (joined.endswith(CLAUSE_ENDINGS) and (duration >= 4.5 or len(joined) >= 56))):
                groups.append(current)
                current = []
        current.append((float(token["start"]), float(token["end"]), text))
    if current:
        groups.append(current)

    cues: list[list] = []
    for group in groups:
        text = current_text(group)
        if not text:
            continue
        start = max(0.0, group[0][0])
        end = max(item[1] for item in group)
        if end <= start:
            end = start + 0.4
        cues.append([start, end, text])
    # 相邻字幕不重叠；过短字幕至少显示 0.4 秒且不压到下一条
    for index, cue in enumerate(cues):
        next_start = cues[index + 1][0] if index + 1 < len(cues) else None
        if next_start is not None and cue[1] > next_start:
            cue[1] = max(cue[0] + 0.1, next_start)
        if cue[1] - cue[0] < 0.4:
            limit = next_start if next_start is not None and next_start > cue[0] else cue[0] + 0.4
            cue[1] = min(cue[0] + 0.4, limit)
            if cue[1] <= cue[0]:
                cue[1] = cue[0] + 0.2
    return [(start, end, text) for start, end, text in cues if end > start]


def transcribe_parakeet(processor, model, device: str, audio_path: Path, progress=None):
    """用 Parakeet（transformers）识别音频，返回 [(start, end, text)]。"""
    import torch

    audio = read_wav_audio(audio_path)
    chunks = split_audio(audio)
    tokens: list[dict] = []
    for index, (offset, chunk) in enumerate(chunks):
        inputs = processor(chunk, sampling_rate=16000, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        # 关键：Parakeet 生成时 attention_mask 必须是整型，布尔 mask 会导致全部输出 blank
        inputs["attention_mask"] = inputs["attention_mask"].long()
        with torch.inference_mode():
            output = model.generate(**inputs, return_dict_in_generate=True)
        _, timestamps = processor.decode(output.sequences.cpu(), durations=output.durations.cpu(),
                                         skip_special_tokens=True)
        for item in (timestamps[0] if timestamps else []):
            text = str(item.get("token", ""))
            if not text:
                continue
            tokens.append({
                "start": offset + float(item["start"]),
                "end": offset + float(item["end"]),
                "text": text,
            })
        if progress:
            progress((index + 1) / len(chunks))
    return tokens_to_cues(tokens)


def main() -> int:
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", required=True, help="任务 JSON 路径")
    parser.add_argument("--lang", default="auto")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--model", default="", help="模型文件夹（Whisper 或 Parakeet）")
    parser.add_argument("--app-root", default="", help="程序目录（用于查找内置模型）")
    parser.add_argument("--format", default="ass",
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

    language = None if args.lang in ("auto", "", "默认语言") else args.lang
    model_path = resolve_model(args.model, args.app_root)
    engine = detect_engine(model_path)
    emit(event="info", index=-1, message=f"模型：{model_path}（{'Parakeet' if engine == 'parakeet' else 'Whisper'}）")
    from tools.subtitle_filter import load_filter_config
    from tools.subtitle_tools import SubtitleSegment
    filter_config = load_filter_config(app_root / "config.ini")

    processor = None
    model = None
    device = ""
    if engine == "parakeet":
        if language in PARAKEET_UNSUPPORTED_LANGUAGES:
            emit(event="error", index=-1,
                 message="Parakeet 模型不支持中文/日语（仅支持英文等欧洲语言），请切换语音模型或语言")
            return 2
        try:
            processor, model, device = load_parakeet(model_path)
        except Exception as exc:  # noqa: BLE001
            emit(event="error", index=-1, message=f"加载 Parakeet 模型失败：{exc}")
            return 1
        emit(event="info", index=-1, message=f"设备：{device}")
    else:
        try:
            from faster_whisper import WhisperModel
        except Exception as exc:  # noqa: BLE001
            emit(event="error", index=-1, message=f"未安装 faster-whisper：{exc}")
            return 2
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
                    if engine == "parakeet":
                        last_report = {"time": 0.0}

                        def report(fraction: float) -> None:
                            now = time.time()
                            if now - last_report["time"] < 1.5 and fraction < 1.0:
                                return
                            last_report["time"] = now
                            emit(event="stage", index=index,
                                 text=f"识别语音 {min(99, int(fraction * 100))}%")

                        emit(event="stage", index=index, text="识别语音 0%")
                        cues = transcribe_parakeet(processor, model, model_device, audio_path, report)
                    else:
                        # word_timestamps=True 让片段结束时间对齐最后一个词，避免用下一句起点填满静音间隔
                        segments, info = model.transcribe(str(audio_path), language=language,
                                                          vad_filter=True, beam_size=5,
                                                          word_timestamps=True)
                        cues = []
                        duration = float(getattr(info, "duration", 0.0) or 0.0)
                        last_report = 0.0
                        for segment in segments:
                            text = (segment.text or "").strip()
                            if text:
                                start = float(segment.start)
                                end = float(segment.end)
                                words = getattr(segment, "words", None) or []
                                word_ends = [float(word.end) for word in words
                                             if getattr(word, "end", None) is not None]
                                if word_ends:
                                    end = min(end, max(word_ends))
                                cues.append((start, end, text))
                            now = time.time()
                            if duration > 0 and now - last_report > 2:
                                last_report = now
                                percent = min(99, int(float(segment.end) / duration * 100))
                                emit(event="stage", index=index, text=f"识别语音 {percent}%")
                    # 通用兜底：无论 Whisper / Parakeet 或以后新增的模型，末尾静音都裁掉
                    cues = trim_cues_to_speech(cues or [], read_wav_audio(audio_path))
                break
            except Exception as exc:  # noqa: BLE001
                lowered = str(exc).lower()
                gpu_error = any(key in lowered for key in ("cuda", "cudnn", "kernel image", "cublas"))
                if attempt == 0 and model_device == "cuda" and gpu_error:
                    # 显卡算力不受支持等运行期错误：整体改用 CPU 重载模型后重试本条
                    emit(event="info", index=-1, message=f"GPU 运行出错，已改用 CPU 重试：{exc}")
                    try:
                        if engine == "parakeet":
                            processor, model, model_device = load_parakeet(model_path, force_cpu=True)
                            emit(event="info", index=-1, message=f"设备：{model_device}")
                        else:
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
