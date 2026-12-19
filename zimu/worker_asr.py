# -*- coding: utf-8 -*-
"""语音字幕识别工作进程（批量）：一次加载模型，处理一批视频。

支持以下模型（按 --model 指定的文件夹内容自动识别）：
- Whisper：faster-whisper，模型文件夹含 model.bin（含 anime-whisper 等 CTranslate2 模型）。
- Parakeet TDT：transformers（AutoModelForTDT），如 nvidia/parakeet-tdt-0.6b-v3。
- Parakeet CTC：transformers（AutoModelForCTC），如日语 parakeet-tdt-0.6b-ja（HF CTC 版）。
- Qwen3-ASR：transformers（Qwen3ASRForConditionalGeneration），如 Qwen3-ASR-0.6B。

用法:
    python worker_asr.py --videos <任务JSON> --lang auto|zh|en|ja --ffmpeg <ffmpeg路径> [--model <模型目录或名称>] [--vad ten|silero|energy]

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
# 原版 v3 不支持中文/日语；日语/中文微调模型按文件夹/配置名识别后放行对应语言
PARAKEET_VARIANT_LANGUAGES = {
    "ja": ("-ja", "_ja", "japanese", '"ja"', "'ja'", "jpn"),
    "zh": ("-zh", "_zh", "chinese", "zh-cn", "zh_cn", "mandarin", '"zh"', "'zh'"),
}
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


def parakeet_language_supported(model_path: str, language: str | None) -> bool:
    """原版 Parakeet v3 不支持中文/日语；`*-ja` / `*-zh` 等微调模型允许对应语言。"""
    if not language or language not in PARAKEET_VARIANT_LANGUAGES:
        return True
    path = Path(model_path)
    hint = path.name.casefold()
    config_file = path / "config.json"
    if config_file.is_file():
        try:
            hint += " " + config_file.read_text(encoding="utf-8", errors="ignore").casefold()
        except OSError:
            pass
    return any(token in hint for token in PARAKEET_VARIANT_LANGUAGES[language])


def detect_engine(model_path: str) -> str:
    """根据模型文件夹内容判断推理引擎：whisper / parakeet / parakeet_ctc / qwen。"""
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
            if "qwen3_asr" in model_type or any("qwen3asr" in item for item in architectures):
                return "qwen"
            if "parakeet" in model_type or any("parakeet" in item for item in architectures):
                if "ctc" in model_type or any("ctc" in item for item in architectures):
                    return "parakeet_ctc"
                return "parakeet"
            if model_type == "whisper":
                return "whisper"
        if (path / "model.bin").is_file():
            return "whisper"
        if (path / "model.safetensors").is_file():
            return "parakeet"
    lowered = str(model_path).lower()
    if "qwen" in lowered:
        return "qwen"
    if "anime-whisper" in lowered:
        return "whisper"
    if "parakeet" in lowered:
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
    from tools.subtitle_tools import SubtitleSegment, detect_video_size, generate_output
    segments = [SubtitleSegment(start=start, end=end, text=text) for start, end, text in cues]
    fps = detect_fps(video, ffmpeg) if fmt in ("sub", "idx") else 25.0
    video_size = detect_video_size(str(video)) if fmt in ("ass", "ssa") else None
    if not generate_output(segments, str(path), fmt, fps, video_size=video_size):
        raise RuntimeError(f"{fmt.upper()} 字幕写入失败")


def _probe_audio_channels(ffmpeg: str, video: Path) -> int:
    """探测首选音轨声道数；失败返回 0（退回 ffmpeg 默认 -ac 1 下混）。"""
    ffmpeg_path = Path(ffmpeg)
    probe_name = "ffprobe.exe" if ffmpeg_path.suffix.lower() == ".exe" else "ffprobe"
    for probe in (str(ffmpeg_path.with_name(probe_name)), "ffprobe"):
        try:
            result = subprocess.run(
                [probe, "-v", "error", "-select_streams", "a:0",
                 "-show_entries", "stream=channels", "-of", "csv=p=0", str(video)],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError:
            continue
        if result.returncode == 0:
            lines = [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]
            if lines:
                try:
                    channels = int(lines[0].split(",")[0])
                except ValueError:
                    channels = 0
                if channels > 0:
                    return channels
    return 0


def _multichannel_downmix_filter(channels: int) -> str | None:
    """多声道（5.1/7.1 等）显式下混：以中置对白为主并混入左右声道。

    ffmpeg 默认 -ac 1 把 5.1 下混成单声道时会明显压低中置声道，
    动画/影视里对白几乎都在中置，直接 -ac 1 会导致语音识别出幻觉或漏句。
    """
    if channels <= 2:
        return None
    return "pan=mono|c0=0.25*FL+0.25*FR+0.5*FC"


def extract_audio(ffmpeg: str, video: Path, target: Path) -> None:
    base = [ffmpeg, "-hide_banner", "-nostdin", "-y", "-i", str(video), "-vn"]
    tail = ["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(target)]
    downmix = _multichannel_downmix_filter(_probe_audio_channels(ffmpeg, video))
    result = None
    if downmix:
        result = subprocess.run(base + ["-af", downmix] + tail, capture_output=True, text=True,
                                encoding="utf-8", errors="replace",
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result is None or result.returncode != 0:
        # 双声道或未知声道布局（如 quad 无 FC）时退回 ffmpeg 默认下混
        result = subprocess.run(base + tail, capture_output=True, text=True, encoding="utf-8",
                                errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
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


def _ten_vad_speech_spans(audio, sample_rate: int = 16000) -> list[tuple[float, float]]:
    """TEN VAD（16k / 256 hop）语音活动区间；未安装或运行失败时返回空列表。"""
    if sample_rate != 16000:
        return []
    try:
        import numpy as np
        from ten_vad import TenVad
    except Exception:  # noqa: BLE001
        return []
    hop = 256
    pcm = np.clip(np.round(audio * 32768.0), -32768, 32767).astype(np.int16)
    remainder = len(pcm) % hop
    if remainder:
        pcm = np.concatenate([pcm, np.zeros(hop - remainder, dtype=np.int16)])
    try:
        vad = TenVad(hop_size=hop, threshold=0.5)
        flags = []
        for start in range(0, len(pcm), hop):
            _probability, flag = vad.process(pcm[start:start + hop])
            flags.append(flag > 0)
    except Exception:  # noqa: BLE001
        return []
    spans: list[tuple[float, float]] = []
    start_index = None
    step = hop / sample_rate
    for index, active in enumerate(flags):
        if active and start_index is None:
            start_index = index
        elif not active and start_index is not None:
            if (index - start_index) * step >= 0.03:
                spans.append((start_index * step, index * step))
            start_index = None
    if start_index is not None and (len(flags) - start_index) * step >= 0.03:
        spans.append((start_index * step, len(flags) * step))
    return spans


def _silero_speech_spans(audio, sample_rate: int = 16000) -> list[tuple[float, float]]:
    """Silero VAD（faster-whisper 随包）；未安装或运行失败时返回空列表。"""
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
        return [
            (float(item["start"]) / sample_rate, float(item["end"]) / sample_rate)
            for item in chunks
            if item.get("end", 0) > item.get("start", 0)
        ]
    except Exception:  # noqa: BLE001 无 faster-whisper/ONNX 或模型加载失败时返回空
        return []


def _speech_spans(audio, sample_rate: int = 16000,
                  method: str = "ten") -> tuple[list[tuple[float, float]], bool]:
    """按用户选择的单一 VAD 方法检测语音区间，不再自动轮询多个模型。

    method: ten（默认，TEN VAD）/ silero（faster-whisper 随包）/ energy（轻量能量检测）。
    所选方法不可用或无结果时才退回能量检测兜底。
    """
    method = (method or "ten").strip().lower()
    if method == "energy":
        return _energy_speech_spans(audio, sample_rate), False
    if method == "silero":
        spans = _silero_speech_spans(audio, sample_rate)
        if spans:
            return spans, True
        return _energy_speech_spans(audio, sample_rate), False
    spans = _ten_vad_speech_spans(audio, sample_rate)
    if spans:
        return spans, True
    return _energy_speech_spans(audio, sample_rate), False


def speech_chunks(audio, sample_rate: int = 16000, method: str = "ten",
                  max_seconds: float = 25.0, pad: float = 0.15) -> list[tuple[float, float]]:
    """按所选 VAD 的语音区间切出带时间戳的片段，供无原生时间戳的模型逐段识别。"""
    total = len(audio) / sample_rate if sample_rate else 0.0
    if total <= 0:
        return []
    spans, _used_vad = _speech_spans(audio, sample_rate, method)
    # 过滤瞬间噪声触发（<80ms），避免把环境音碎片当成语音送去识别
    spans = [(start, end) for start, end in spans if end - start >= 0.08]
    if not spans:
        return []
    merged: list[list[float]] = []
    for start, end in spans:
        start = max(0.0, start - pad)
        end = min(total, end + pad)
        if end <= start:
            continue
        if merged and start - merged[-1][1] <= 0.45:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    chunks: list[tuple[float, float]] = []
    for start, end in merged:
        cursor = start
        while cursor < end - 1e-3:
            piece_end = min(end, cursor + max_seconds)
            chunks.append((cursor, piece_end))
            cursor = piece_end
    return chunks


def trim_cues_to_speech(cues: list[tuple[float, float, str]], audio,
                        sample_rate: int = 16000,
                        method: str = "ten") -> list[tuple[float, float, str]]:
    """通用兜底：按所选 VAD 的语音活动区间裁掉字幕末尾拖进静音段的时间。

    method 由界面“默认静音区间检测”选择（默认 TEN VAD；另可选 Silero / 能量检测），
    只运行所选方法，不再重复轮询多个 VAD；只裁剪明显落在静音里的尾部（>=0.30 秒），
    保留 0.12~0.18 秒余量，避免切断尾音，也不会改动本来正常的字幕。
    """
    if not cues or audio is None or len(audio) == 0:
        return cues
    spans, used_vad = _speech_spans(audio, sample_rate, method)
    if not spans:
        return cues
    pad = 0.12 if used_vad else 0.18
    trimmed_cues = []
    for start, end, text in cues:
        speech_start = None
        speech_end = start
        for span_start, span_end in spans:
            overlap = min(end, span_end) - max(start, span_start)
            # 忽略只在句尾擦到一点点的人声段（通常是下一句起点），避免把拖尾误判成语音
            if overlap >= 0.12:
                speech_end = max(speech_end, min(end, span_end))
                if speech_start is None or span_start < speech_start:
                    speech_start = span_start
        # 开头落在长静音里的（例如无词级时间戳时整段从 0 秒开始）也裁到语音起点前
        if speech_start is not None and speech_start - start >= 0.30:
            trimmed_start = max(start, speech_start - pad)
            if end - trimmed_start >= 0.15:
                start = trimmed_start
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


def load_parakeet_ctc(model_path: str, force_cpu: bool = False):
    """加载 transformers Parakeet CTC 模型（如日语 parakeet-tdt-0.6b-ja 的 HF 转换版）。"""
    import torch
    from transformers import AutoModelForCTC, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForCTC.from_pretrained(model_path)
    device = "cpu" if force_cpu or not torch.cuda.is_available() else "cuda"
    model.to(device)
    model.eval()
    return processor, model, device


def transcribe_parakeet_ctc(processor, model, device: str, audio_path: Path,
                            vad_method: str = "ten", progress=None):
    """Parakeet CTC 无 token 时间戳：按所选 VAD 切段，逐段识别并用语音区间作为时间。"""
    import torch

    audio = read_wav_audio(audio_path)
    # 日语版 parakeet-ctc 的声学位置编码/CTC 输出对长段不稳定：25 秒连续语音会截断前半段，
    # 实测切成 <=10 秒的小段识别更完整（试过在低能量处下刀，CER 反而升高，已保留固定分段）。
    spans = speech_chunks(audio, method=vad_method, max_seconds=10.0)
    cues: list[tuple[float, float, str]] = []
    for index, (start, end) in enumerate(spans):
        chunk = audio[max(0, int(start * 16000)):max(0, int(end * 16000))]
        if len(chunk) < 400:
            continue
        inputs = processor(chunk, sampling_rate=16000, return_tensors="pt")
        inputs = {key: (value.to(device) if hasattr(value, "to") else value)
                  for key, value in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits
        ids = logits.argmax(dim=-1)
        decoder = getattr(processor, "batch_decode", None) or processor.tokenizer.batch_decode
        texts = decoder(ids, skip_special_tokens=True)
        text = " ".join(str(item).strip() for item in texts).strip()
        if text and any(char.isalnum() for char in text):
            cues.extend(split_ctc_text_cues(start, end, text))
        if progress:
            progress((index + 1) / max(1, len(spans)))
    return cues


def split_ctc_text_cues(start: float, end: float,
                        text: str) -> list[tuple[float, float, str]]:
    """把无时间戳模型的长段文本按句末标点拆成多条字幕，按字符数比例分配时间。"""
    text = text.strip()
    if not text:
        return []
    duration = max(0.0, end - start)
    if duration < 4.0 or len(text) < 10:
        return [(start, end, text)]
    pieces = [piece.strip() for piece in re.split(r"(?<=[。！？!?；;])", text) if piece.strip()]
    if len(pieces) <= 1:
        return [(start, end, text)]
    total = sum(len(piece) for piece in pieces)
    if total <= 0:
        return [(start, end, text)]
    cues: list[tuple[float, float, str]] = []
    cursor = start
    for index, piece in enumerate(pieces):
        if index == len(pieces) - 1:
            piece_end = end
        else:
            piece_end = cursor + duration * len(piece) / total
        if piece_end > cursor + 0.05:
            cues.append((cursor, piece_end, piece))
        cursor = piece_end
    return cues


def _qwen3_asr_config(model_path: Path):
    """读取 Qwen3-ASR 配置；兼容旧仓库 thinker_config 嵌套格式与旧子配置名。"""
    from transformers import Qwen3ASRConfig

    raw = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    if "thinker_config" in raw:
        thinker = raw["thinker_config"]
        audio_cfg = dict(thinker.get("audio_config", {}))
        if audio_cfg.get("model_type") == "qwen3_asr_audio_encoder":
            audio_cfg["model_type"] = "qwen3_asr_encoder"
        return Qwen3ASRConfig(
            audio_config=audio_cfg,
            text_config=dict(thinker.get("text_config", {})),
            audio_token_id=thinker.get("audio_token_id"),
            audio_start_token_id=thinker.get("audio_start_token_id"),
            audio_end_token_id=thinker.get("audio_end_token_id"),
            initializer_range=thinker.get("initializer_range", 0.02),
        )
    return Qwen3ASRConfig.from_pretrained(str(model_path))


def load_qwen(model_path: str, force_cpu: bool = False):
    """加载 Qwen3-ASR（transformers），兼容权重 thinker.* 前缀与旧配置结构。"""
    import torch
    from safetensors.torch import load_file
    from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

    path = Path(model_path)
    processor = AutoProcessor.from_pretrained(model_path)
    config = _qwen3_asr_config(path)
    model = Qwen3ASRForConditionalGeneration(config)
    weights = path / "model.safetensors"
    if not weights.is_file():
        candidates = sorted(path.glob("model-*.safetensors"))
        if not candidates:
            raise RuntimeError(f"Qwen3-ASR 缺少 model.safetensors：{path}")
        state = {}
        for item in candidates:
            state.update(load_file(str(item)))
    else:
        state = load_file(str(weights))
    renamed = {}
    for key, value in state.items():
        if key.startswith("thinker.audio_tower.proj1."):
            renamed["model.multi_modal_projector.linear_1." + key.split(".proj1.", 1)[1]] = value
        elif key.startswith("thinker.audio_tower.proj2."):
            renamed["model.multi_modal_projector.linear_2." + key.split(".proj2.", 1)[1]] = value
        elif key.startswith("thinker.audio_tower."):
            renamed["model.audio_tower." + key[len("thinker.audio_tower."):]] = value
        elif key.startswith("thinker.model."):
            renamed["model.language_model." + key[len("thinker.model."):]] = value
        elif key.startswith("thinker.lm_head."):
            renamed[key[len("thinker."):]] = value
        elif key.startswith("thinker.") and key.startswith("thinker.multi_modal_projector."):
            renamed["model." + key[len("thinker."):]] = value
        else:
            renamed[key] = value
    model.load_state_dict(renamed, strict=False)
    device = "cpu" if force_cpu or not torch.cuda.is_available() else "cuda"
    if device == "cuda":
        try:
            model = model.to(device=device, dtype=torch.bfloat16)
        except Exception:  # noqa: BLE001 老卡不支持 bfloat16 时用 float16
            model = model.to(device=device, dtype=torch.float16)
    else:
        model = model.to(device="cpu", dtype=torch.float32)
    model.eval()
    return processor, model, device


QWEN_LANGUAGE_NAMES = {
    "ja": "Japanese", "zh": "Chinese", "en": "English", "ko": "Korean",
    "yue": "Cantonese", "fr": "French", "de": "German", "es": "Spanish",
}


def _qwen_prompt(language: str | None) -> str:
    prompt = ("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n"
              "<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
              "<|im_start|>assistant\n")
    if language:
        prompt += f"language {language}<asr_text>"
    return prompt


def transcribe_qwen(processor, model, device: str, audio_path: Path, language: str | None = None,
                    vad_method: str = "ten", progress=None):
    """Qwen3-ASR 无原生时间戳：按所选 VAD 切段识别，逐段输出字幕。"""
    import numpy as np
    import torch

    audio = read_wav_audio(audio_path)
    spans = speech_chunks(audio, method=vad_method, max_seconds=25.0)
    lang_name = QWEN_LANGUAGE_NAMES.get((language or "").casefold())
    prompt = _qwen_prompt(lang_name)
    cues: list[tuple[float, float, str]] = []
    for index, (start, end) in enumerate(spans):
        chunk = audio[max(0, int(start * 16000)):max(0, int(end * 16000))]
        if len(chunk) < 400:
            continue
        # Qwen3-ASR 编码器要求特征帧数为 100 的整数倍（即音频时长按整秒补齐）
        target = max(1, int(np.ceil(len(chunk) / 16000.0))) * 16000
        if len(chunk) < target:
            chunk = np.pad(chunk, (0, target - len(chunk)))
        inputs = processor(text=prompt, audio=chunk, sampling_rate=16000, return_tensors="pt")
        input_length = int(inputs["input_ids"].shape[1])
        prepared = {}
        for key, value in inputs.items():
            if hasattr(value, "to"):
                value = value.to(device)
            if getattr(value, "is_floating_point", lambda: False)():
                value = value.to(dtype=model.dtype)
            prepared[key] = value
        with torch.inference_mode():
            output = model.generate(**prepared, max_new_tokens=256, do_sample=False)
        generated = output[:, input_length:] if output.shape[1] > input_length else output
        texts = processor.batch_decode(generated, skip_special_tokens=True)
        text = " ".join(str(item).strip() for item in texts).strip()
        if "<asr_text>" in text:
            text = text.split("<asr_text>", 1)[1].strip()
        text = re.sub(r"^language\s+\S+\s*", "", text).strip()
        if text:
            cues.append((start, end, text))
        if progress:
            progress((index + 1) / max(1, len(spans)))
    return cues


WHISPER_ALIGN_PROBE_CODE = r'''
import sys
import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.tokenizer import Tokenizer

model = WhisperModel(sys.argv[1], device="cpu", compute_type="int8", cpu_threads=1)
language = "ja" if model.model.is_multilingual else "en"
tokenizer = Tokenizer(model.hf_tokenizer, model.model.is_multilingual,
                      task="transcribe", language=language)
features = model.feature_extractor(np.zeros(16000, dtype=np.float32))
encoder_output = model.encode(features)
model.find_alignment(tokenizer, [[tokenizer.eot - 1]], encoder_output, 25,
                     median_filter_width=7)
print("ZIMU_ALIGN_PROBE_OK")
'''
# 官方 large-v3 / turbo 转换版已知支持词级时间戳，跳过探测以节省启动时间
KNOWN_SAFE_WHISPER_MODELS = {"faster-whisper-large-v3", "faster-whisper-large-v3-turbo"}


def whisper_word_timestamps_supported(model_path: str | Path, timeout: int = 180) -> bool:
    """在独立子进程中探测模型能否安全执行对齐（word_timestamps）。

    部分蒸馏/特殊转换版 Whisper（如 anime-whisper、kotoba-whisper）的
    对齐头与解码层不匹配，直接开启 word_timestamps 会触发 CTranslate2 原生崩溃，
    无法用 try/except 捕获；因此用子进程探测，崩溃只影响子进程，结果缓存到临时目录。
    """
    model_dir = Path(model_path)
    name = model_dir.name.casefold()
    if name in KNOWN_SAFE_WHISPER_MODELS:
        return True
    try:
        model_bin = model_dir / "model.bin"
        stat = model_bin.stat()
        signature = f"{stat.st_size}:{int(stat.st_mtime)}"
    except OSError:
        return False
    cache_path = Path(tempfile.gettempdir()) / "zimu_whisper_align_cache.json"
    cache: dict = {}
    try:
        loaded = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            cache = loaded
    except (OSError, ValueError):
        cache = {}
    cache_key = str(model_dir.resolve()).casefold()
    entry = cache.get(cache_key)
    if isinstance(entry, dict) and entry.get("signature") == signature and isinstance(
            entry.get("safe"), bool):
        return entry["safe"]
    safe = False
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    try:
        result = subprocess.run(
            [sys.executable, "-c", WHISPER_ALIGN_PROBE_CODE, str(model_dir)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        safe = result.returncode == 0 and "ZIMU_ALIGN_PROBE_OK" in (result.stdout or "")
    except (OSError, subprocess.SubprocessError):
        safe = False
    cache[cache_key] = {"signature": signature, "safe": safe}
    try:
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass
    return safe


def is_chunked_whisper_model(model_path: str) -> bool:
    """自动判断是否改用分段识别：无法安全使用词级时间戳的 Whisper 模型
    （如 anime-whisper、kotoba-whisper）改走 VAD 分段路径，避免原生崩溃。"""
    return not whisper_word_timestamps_supported(model_path)


def transcribe_whisper_chunked(model, audio_path: Path, language: str | None = None,
                               vad_method: str = "ten", progress=None):
    """按 VAD 语音区间切段后逐段调用 faster-whisper，避免蒸馏 Whisper 的时间戳问题。"""
    audio = read_wav_audio(audio_path)
    spans = speech_chunks(audio, method=vad_method, max_seconds=25.0)
    cues: list[tuple[float, float, str]] = []
    for index, (start, end) in enumerate(spans):
        chunk = audio[max(0, int(start * 16000)):max(0, int(end * 16000))]
        if len(chunk) < 400:
            continue
        segments, _info = model.transcribe(
            chunk, language=language, vad_filter=False, beam_size=5,
            word_timestamps=False, condition_on_previous_text=False)
        text = "".join(segment.text for segment in segments).strip()
        if text and any(char.isalnum() for char in text):
            cues.append((start, end, text))
        if progress:
            progress((index + 1) / max(1, len(spans)))
    return cues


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
    parser.add_argument("--vad", default="ten", choices=["ten", "silero", "energy"],
                        help="静音区间检测：ten=TEN VAD（默认）/silero/energy")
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
    engine_labels = {
        "whisper": "Whisper/CTranslate2",
        "parakeet": "Parakeet TDT",
        "parakeet_ctc": "Parakeet CTC（日语版）",
        "qwen": "Qwen3-ASR",
    }
    emit(event="info", index=-1,
         message=f"模型：{model_path}（{engine_labels.get(engine, engine)}）；静音检测：{args.vad}")
    chunked_whisper = False
    if engine == "whisper":
        chunked_whisper = is_chunked_whisper_model(model_path)
        if chunked_whisper:
            emit(event="info", index=-1,
                 message="该 Whisper 模型不支持词级时间戳，已自动改用 VAD 分段识别")
    from tools.subtitle_filter import load_filter_config
    from tools.subtitle_tools import SubtitleSegment
    filter_config = load_filter_config(app_root / "config.ini")

    processor = None
    model = None
    device = ""
    if engine in ("parakeet", "parakeet_ctc"):
        if not parakeet_language_supported(model_path, language):
            supported_hint = "日语请选择 parakeet-tdt-0.6b-ja 等 *-ja 日语微调模型，中文请使用中文微调模型或 Whisper"
            emit(event="error", index=-1,
                 message=f"原版 Parakeet v3 不支持所选语言（{language}）；{supported_hint}")
            return 2
        try:
            if engine == "parakeet_ctc":
                processor, model, device = load_parakeet_ctc(model_path)
            else:
                processor, model, device = load_parakeet(model_path)
        except Exception as exc:  # noqa: BLE001
            emit(event="error", index=-1, message=f"加载 Parakeet 模型失败：{exc}")
            return 1
        emit(event="info", index=-1, message=f"设备：{device}")
    elif engine == "qwen":
        try:
            processor, model, device = load_qwen(model_path)
        except Exception as exc:  # noqa: BLE001
            emit(event="error", index=-1, message=f"加载 Qwen3-ASR 模型失败：{exc}")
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
                    if engine in ("parakeet", "parakeet_ctc", "qwen") or chunked_whisper:
                        last_report = {"time": 0.0}

                        def report(fraction: float) -> None:
                            now = time.time()
                            if now - last_report["time"] < 1.5 and fraction < 1.0:
                                return
                            last_report["time"] = now
                            emit(event="stage", index=index,
                                 text=f"识别语音 {min(99, int(fraction * 100))}%")

                        emit(event="stage", index=index, text="识别语音 0%")
                        if engine == "parakeet":
                            cues = transcribe_parakeet(
                                processor, model, model_device, audio_path, report)
                        elif engine == "parakeet_ctc":
                            cues = transcribe_parakeet_ctc(
                                processor, model, model_device, audio_path, args.vad, report)
                        elif engine == "qwen":
                            cues = transcribe_qwen(
                                processor, model, model_device, audio_path, language,
                                args.vad, report)
                        else:
                            cues = transcribe_whisper_chunked(
                                model, audio_path, language, args.vad, report)
                    else:
                        def run_whisper(word_timestamps: bool) -> list[tuple[float, float, str]]:
                            # word_timestamps=True 让片段结束时间对齐最后一个词，避免用下一句起点填满静音间隔；
                            # 只有选择 Silero 时才启用 faster-whisper 内置 Silero，避免重复运行多个 VAD
                            segments, info = model.transcribe(str(audio_path), language=language,
                                                              vad_filter=(args.vad == "silero"), beam_size=5,
                                                              word_timestamps=word_timestamps)
                            collected: list[tuple[float, float, str]] = []
                            duration = float(getattr(info, "duration", 0.0) or 0.0)
                            last_report = 0.0
                            for segment in segments:
                                text = (segment.text or "").strip()
                                if text:
                                    start = float(segment.start)
                                    end = float(segment.end)
                                    if duration > 0 and start >= duration - 0.05:
                                        continue  # 丢弃 Whisper 结尾静音幻觉出的超出音频时长的片段
                                    if duration > 0:
                                        end = min(end, duration)
                                    words = getattr(segment, "words", None) or []
                                    word_ends = [float(word.end) for word in words
                                                 if getattr(word, "end", None) is not None]
                                    if word_ends:
                                        end = min(end, max(word_ends))
                                    if end - start >= 0.05:
                                        collected.append((start, end, text))
                                now = time.time()
                                if duration > 0 and now - last_report > 2:
                                    last_report = now
                                    percent = min(99, int(float(segment.end) / duration * 100))
                                    emit(event="stage", index=index, text=f"识别语音 {percent}%")
                            return collected

                        try:
                            cues = run_whisper(True)
                        except Exception as align_exc:  # noqa: BLE001
                            lowered = str(align_exc).lower()
                            if any(key in lowered for key in ("cuda", "cudnn", "kernel image", "cublas")):
                                raise
                            emit(event="info", index=index,
                                 message="词级时间戳对齐失败，已改用普通分段识别重试")
                            cues = run_whisper(False)
                    # 通用兜底：按所选 VAD 裁掉末尾拖进静音段的时间
                    cues = trim_cues_to_speech(cues or [], read_wav_audio(audio_path),
                                               method=args.vad)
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
                        elif engine == "parakeet_ctc":
                            processor, model, model_device = load_parakeet_ctc(
                                model_path, force_cpu=True)
                            emit(event="info", index=-1, message=f"设备：{model_device}")
                        elif engine == "qwen":
                            processor, model, model_device = load_qwen(model_path, force_cpu=True)
                            emit(event="info", index=-1, message=f"设备：{model_device}")
                        else:
                            model = WhisperModel(model_path, device="cpu", compute_type="int8")
                            model_device = "cpu"
                            emit(event="info", index=-1, message="设备：cpu（int8）")
                        continue
                    except Exception as reload_exc:  # noqa: BLE001
                        emit(event="error", index=index, message=f"语音识别失败：{exc}（CPU 兜底也失败：{reload_exc}）")
                        cues = None
                        break
                emit(event="error", index=index, message=f"语音识别失败：{exc}")
                cues = None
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
        from tools.subtitle_filter import tidy_asr_cues
        cues, tidy_stats = tidy_asr_cues(
            [(segment.start, segment.end, segment.text) for segment in cues])
        if tidy_stats["merged"] or tidy_stats["removed"] or tidy_stats["corrected"]:
            emit(event="info", index=index,
                 message=f"结果整理：合并同句 {tidy_stats['merged']} 条，"
                         f"纠错 {tidy_stats['corrected']} 条，删除重复 {tidy_stats['removed']} 条")
        if not cues:
            emit(event="empty", index=index)
            continue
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
