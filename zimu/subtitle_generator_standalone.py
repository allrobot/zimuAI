# -*- coding: utf-8 -*-
"""独立字幕生成工具 - 使用本地Whisper模型从音频/视频生成字幕文件"""
import os
import sys

# 修复 Windows 控制台编码问题（GBK 无法处理 emoji 等 Unicode 字符）
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

if getattr(sys, 'frozen', False):
    exe_dir = os.path.dirname(os.path.abspath(sys.argv[0]))
else:
    exe_dir = os.path.dirname(os.path.abspath(__file__))

libs_dir = os.path.join(exe_dir, 'libs')

sys.path.insert(0, libs_dir)
sys.path.insert(0, exe_dir)

dll_paths = [libs_dir]

ctranslate2_dir = os.path.join(libs_dir, 'ctranslate2')
if os.path.exists(ctranslate2_dir):
    dll_paths.append(ctranslate2_dir)
    
ctranslate2_libs_dir = os.path.join(ctranslate2_dir, 'libs')
if os.path.exists(ctranslate2_libs_dir):
    dll_paths.append(ctranslate2_libs_dir)

numpy_libs_dir = os.path.join(libs_dir, 'numpy.libs')
if os.path.exists(numpy_libs_dir):
    dll_paths.append(numpy_libs_dir)

av_libs_dir = os.path.join(libs_dir, 'av.libs')
if os.path.exists(av_libs_dir):
    dll_paths.append(av_libs_dir)

onnxruntime_libs_dir = os.path.join(libs_dir, 'onnxruntime')
if os.path.exists(onnxruntime_libs_dir):
    dll_paths.append(onnxruntime_libs_dir)

for root, dirs, files in os.walk(libs_dir):
    if root.endswith('.libs'):
        dll_paths.append(root)
    for file in files:
        if file.endswith('.dll') or file.endswith('.pyd'):
            dll_paths.append(root)
            break

dll_paths = list(set(dll_paths))

for dll_path in dll_paths:
    if hasattr(os, 'add_dll_directory'):
        try:
            os.add_dll_directory(dll_path)
        except:
            pass

os.environ['PATH'] = os.pathsep.join(dll_paths) + os.pathsep + os.environ.get('PATH', '')

# 预加载 python3.dll（av 和 tokenizers 的 .pyd 都依赖它）
import ctypes
python3_dll = os.path.join(libs_dir, 'python3.dll')
if os.path.exists(python3_dll):
    try:
        ctypes.WinDLL(python3_dll)
    except Exception:
        pass

# 预加载 av.libs 中的所有 DLL（修复 PyAV 在冻结环境下的 DLL 加载问题）
av_libs_path = os.path.join(libs_dir, 'av.libs')
if os.path.exists(av_libs_path):
    for dll_file in os.listdir(av_libs_path):
        if dll_file.endswith('.dll'):
            dll_full_path = os.path.join(av_libs_path, dll_file)
            try:
                ctypes.WinDLL(dll_full_path)
            except Exception:
                pass

# 预加载 ctranslate2 目录中的所有 DLL
ct2_dir = os.path.join(libs_dir, 'ctranslate2')
if os.path.exists(ct2_dir):
    for dll_file in os.listdir(ct2_dir):
        if dll_file.endswith('.dll'):
            dll_full_path = os.path.join(ct2_dir, dll_file)
            try:
                ctypes.WinDLL(dll_full_path)
            except Exception:
                pass

# 预加载 numpy.libs 中的所有 DLL
np_libs_path = os.path.join(libs_dir, 'numpy.libs')
if os.path.exists(np_libs_path):
    for dll_file in os.listdir(np_libs_path):
        if dll_file.endswith('.dll'):
            dll_full_path = os.path.join(np_libs_path, dll_file)
            try:
                ctypes.WinDLL(dll_full_path)
            except Exception:
                pass

# ===== CUDA 运行时配置（兼容 GTX 960 ~ RTX 50 系列）=====
# 必须在 ctranslate2 / faster_whisper 导入前完成：选定 CUDA 版本、
# 检测 GPU 架构，架构不兼容时回退 CPU，避免 cudaErrorNoKernelImageForDevice
import subprocess

_CUDA_FORCE_CPU = False
_GPU_INFO = None  # (name, major, minor)


def _query_gpu_compute_cap():
    """通过 nvidia-smi 查询 GPU 名称与 compute capability，失败返回 None"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,compute_cap",
             "--format=csv,noheader,nounits"],
            capture_output=True, encoding="utf-8", errors="ignore", timeout=5,
        )
        if result.returncode != 0 or not result.stdout.strip():
            return None
        line = result.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            return None
        cap_parts = parts[1].split(".")
        return (parts[0], int(cap_parts[0]),
                int(cap_parts[1]) if len(cap_parts) > 1 else 0)
    except Exception:
        return None


def _setup_cuda_runtime_standalone():
    """配置 CUDA 运行时：优先用 libs 自带 CUDA DLL，否则回退系统 CUDA toolkit。

    兼容 GTX 960 (sm_52) ~ RTX 50 (sm_120)：
      - CTranslate2 4.x wheel 基于 CUDA 12.x 编译，CUDA 12.0 起移除了
        sm_35/37/50/52/53（Kepler、第一代 Maxwell）的 kernel image，
        因此 GTX 960 等老卡在 CUDA 12 下必须回退 CPU。
      - 优先级：CUDA 12.x（12.8 起支持 Blackwell sm_120）> CUDA 11.x。
    """
    global _CUDA_FORCE_CPU, _GPU_INFO
    _GPU_INFO = _query_gpu_compute_cap()

    # 判断 libs 目录是否已自带 CUDA 运行时 DLL（cublas/cudart/cudnn）
    libs_has_cuda = False
    if os.path.isdir(libs_dir):
        for _root, _dirs, _files in os.walk(libs_dir):
            for _f in _files:
                _lf = _f.lower()
                if _lf.startswith(("cublas", "cudart", "cudnn")) and _lf.endswith(".dll"):
                    libs_has_cuda = True
                    break
            if libs_has_cuda:
                break

    # libs 未自带 CUDA DLL 时，从系统 CUDA toolkit 补充（优先 12.x，回退 11.x）
    chosen_major = None
    if not libs_has_cuda:
        cuda_root = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
        if os.path.isdir(cuda_root):
            versions = []
            for name in os.listdir(cuda_root):
                if not name.startswith("v"):
                    continue
                p = name[1:].split(".")
                if len(p) < 2:
                    continue
                try:
                    major, minor = int(p[0]), int(p[1])
                except ValueError:
                    continue
                bin_dir = os.path.join(cuda_root, name, "bin")
                if os.path.isdir(bin_dir):
                    versions.append((major, minor, bin_dir))
            cuda12 = [v for v in versions if v[0] == 12]
            if cuda12:
                cuda12.sort(key=lambda x: (x[0], x[1]), reverse=True)
                chosen = cuda12[0]
            else:
                cuda11 = [v for v in versions if v[0] == 11]
                cuda11.sort(key=lambda x: (x[0], x[1]), reverse=True)
                chosen = cuda11[0] if cuda11 else None
            if chosen:
                _, _, chosen_bin = chosen
                chosen_major = chosen[0]
                os.environ["CUDA_PATH"] = os.path.dirname(chosen_bin)
                # 前置到 PATH（libs 目录已在最前，系统 CUDA 紧随其后）
                os.environ["PATH"] = chosen_bin + os.pathsep + os.environ.get("PATH", "")

    # GPU 架构兼容性判断：sm < 60（Maxwell/Kepler，如 GTX 960）在
    # CUDA 12 下无 kernel image → 强制 CPU
    if _GPU_INFO is not None:
        _, major, minor = _GPU_INFO
        cuda12_in_use = (chosen_major == 12) or (libs_has_cuda and chosen_major is None)
        if cuda12_in_use and (major, minor) < (6, 0):
            _CUDA_FORCE_CPU = True
        else:
            _CUDA_FORCE_CPU = False

_setup_cuda_runtime_standalone()

import json
import time
import tempfile
import re
import configparser
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

# 懒加载 faster_whisper 和 ctranslate2
faster_whisper = None
ctranslate2 = None
whisper_model = None  # 缓存已加载的模型，避免批量处理时重复加载

# 全局变量用于中断处理
interrupted = False


def load_dependencies():
    """懒加载依赖库"""
    global faster_whisper, ctranslate2

    # 先尝试直接导入，成功则静默返回
    try:
        import faster_whisper as fw
        import ctranslate2 as ct
        faster_whisper = fw
        ctranslate2 = ct
        return True
    except Exception as first_error:
        # 导入失败时才输出诊断信息
        print("=" * 60)
        print("依赖库诊断信息")
        print("=" * 60)
        print(f"Python 版本: {sys.version}")
        print(f"sys.executable: {sys.executable}")
        print(f"sys.argv[0]: {sys.argv[0]}")
        print(f"exe_dir: {exe_dir}")
        print(f"libs_dir: {libs_dir}")
        print(f"libs_dir 存在: {os.path.exists(libs_dir)}")

        if os.path.exists(libs_dir):
            print(f"libs_dir 内容:")
            for item in os.listdir(libs_dir):
                print(f"  - {item}")

        print(f"sys.path (前5项):")
        for i, p in enumerate(sys.path[:5]):
            print(f"  [{i}] {p}")

        print(f"PATH 环境变量 (前5项):")
        path_items = os.environ.get('PATH', '').split(os.pathsep)
        for i, p in enumerate(path_items[:5]):
            print(f"  [{i}] {p}")

        # 逐步导入测试，定位具体失败的模块
        test_modules = [
            ('numpy', 'numpy'),
            ('ctranslate2', 'ctranslate2'),
            ('tokenizers', 'tokenizers'),
            ('av', 'av'),
            ('onnxruntime', 'onnxruntime'),
            ('faster_whisper', 'faster_whisper'),
        ]

        for display_name, module_name in test_modules:
            try:
                __import__(module_name)
                print(f"  OK {display_name}: 导入成功")
            except Exception as e:
                print(f"  Error {display_name}: 导入失败 - {e}")

        print("=" * 60)
        print(f"\n错误：缺少依赖库: {first_error}")
        print("请安装所需依赖：pip install faster-whisper ctranslate2")
        return False


def signal_handler(signum, frame):
    """处理中断信号"""
    global interrupted
    interrupted = True
    print("\nWARING  已中断！正在清理...")


@dataclass
class SubtitleSegment:
    """字幕片段数据类"""
    start: float
    end: float
    text: str


LANGUAGE_NAMES = {
    "en": "英语",
    "zh": "中文",
    "ja": "日语",
    "ko": "韩语",
    "fr": "法语",
    "de": "德语",
    "es": "西班牙语",
    "it": "意大利语",
    "ru": "俄语",
    "pt": "葡萄牙语",
    "nl": "荷兰语",
    "pl": "波兰语",
    "tr": "土耳其语",
    "vi": "越南语",
    "th": "泰语",
    "id": "印尼语",
    "ms": "马来语",
    "hi": "印地语",
    "ar": "阿拉伯语",
    "he": "希伯来语",
    "cs": "捷克语",
    "sk": "斯洛伐克语",
    "hu": "匈牙利语",
    "ro": "罗马尼亚语",
    "uk": "乌克兰语",
    "sv": "瑞典语",
    "da": "丹麦语",
    "no": "挪威语",
    "fi": "芬兰语",
    "el": "希腊语",
    "bg": "保加利亚语",
    "hr": "克罗地亚语",
    "sr": "塞尔维亚语",
    "sl": "斯洛文尼亚语",
    "et": "爱沙尼亚语",
    "lv": "拉脱维亚语",
    "lt": "立陶宛语",
    "fa": "波斯语",
    "ur": "乌尔都语",
    "bn": "孟加拉语",
    "ta": "泰米尔语",
    "te": "泰卢固语",
    "ml": "马拉雅拉姆语",
    "kn": "卡纳达语",
    "mr": "马拉地语",
    "ne": "尼泊尔语",
    "si": "僧伽罗语",
    "km": "高棉语",
    "lo": "老挝语",
    "my": "缅甸语",
    "tl": "他加禄语",
    "jw": "爪哇语",
    "su": "巽他语",
    "ca": "加泰罗尼亚语",
    "eu": "巴斯克语",
    "gl": "加利西亚语",
    "cy": "威尔士语",
    "ga": "爱尔兰语",
    "is": "冰岛语",
    "mk": "马其顿语",
    "sq": "阿尔巴尼亚语",
    "bs": "波斯尼亚语",
    "mt": "马耳他语",
    "az": "阿塞拜疆语",
    "uz": "乌兹别克语",
    "kk": "哈萨克语",
    "ky": "吉尔吉斯语",
    "tg": "塔吉克语",
    "tk": "土库曼语",
    "mn": "蒙古语",
    "zh-CN": "简体中文",
    "zh-TW": "繁体中文",
    "zh-YUE": "粤语",
}


class SubtitleLog:
    """字幕生成日志管理类"""
    LOG_FILE = ".subtitle_log.json"

    def __init__(self, directory: str):
        self.log_path = Path(directory) / self.LOG_FILE
        self.data = self._load()

    def _load(self) -> Dict[str, Dict]:
        if self.log_path.exists():
            try:
                with open(self.log_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _save(self):
        try:
            with open(self.log_path, 'w', encoding='utf-8') as f:
                json.dump(self.data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"警告：保存日志失败: {e}")

    def get_status(self, video_path: str) -> Optional[str]:
        key = os.path.abspath(video_path)
        entry = self.data.get(key)
        return entry.get('status') if entry else None

    def set_status(self, video_path: str, status: str, error_msg: str = ""):
        key = os.path.abspath(video_path)
        self.data[key] = {
            'status': status,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'error': error_msg
        }
        self._save()

    def is_failed(self, video_path: str) -> bool:
        return self.get_status(video_path) == 'failed'

    def is_success(self, video_path: str) -> bool:
        return self.get_status(video_path) == 'success'

    def get_failed_count(self) -> int:
        return sum(1 for entry in self.data.values() if entry.get('status') == 'failed')

    def get_success_count(self) -> int:
        return sum(1 for entry in self.data.values() if entry.get('status') == 'success')


def check_ffmpeg() -> bool:
    """检查 FFmpeg 是否可用"""
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding='utf-8',
            errors='ignore'
        )
        return result.returncode == 0
    except FileNotFoundError:
        return False


def format_timestamp(seconds: float, fmt: str = "srt") -> str:
    """格式化时间戳"""
    if fmt.lower() == "srt":
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
    elif fmt.lower() == "vtt":
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"
    elif fmt.lower() == "ass":
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        centisecs = int((seconds % 1) * 100)
        return f"{hours}:{minutes:02d}:{secs:02d}.{centisecs:02d}"
    return f"{seconds:.3f}"


def post_process_transcript(text: str) -> str:
    """后处理转录文本"""
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'([.!?,;:])([^\s])', r'\1 \2', text)
    replacements = {
        " .": "。",
        " ,": "，",
        " !": "！",
        " ?": "？",
        " :": "：",
        " ;": "；",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def extract_audio(input_path: str, output_path: str) -> bool:
    """从视频或音频文件中提取音频"""
    if not os.path.exists(input_path):
        print(f"   ❌ 输入文件不存在: {input_path}")
        return False

    print(f"   正在提取音频...")

    try:
        probe_cmd = [
            "ffprobe",
            "-v", "error",
            "-show_entries", "stream=codec_type",
            "-of", "json",
            input_path
        ]
        probe_result = subprocess.run(
            probe_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding='utf-8',
            errors='ignore'
        )

        has_audio = False
        if probe_result.returncode == 0:
            try:
                probe_data = json.loads(probe_result.stdout)
                streams = probe_data.get('streams', [])
                for stream in streams:
                    if stream.get('codec_type') == 'audio':
                        has_audio = True
                        break
            except Exception as e:
                print(f"   警告：无法解析 ffprobe 输出: {e}")
                has_audio = True
        else:
            print(f"   警告：ffprobe 检查失败，假设文件有音频")
            has_audio = True

        if not has_audio:
            print(f"   ⏭️ 视频文件没有音频轨道，跳过")
            return False

        cmd = [
            "ffmpeg",
            "-y",
            "-i", input_path,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            output_path
        ]

        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding='utf-8',
            errors='ignore'
        )

        if result.returncode != 0:
            print(f"   错误：FFmpeg 提取音频失败")
            try:
                stderr_text = result.stderr if isinstance(result.stderr, str) else result.stderr.decode('utf-8', errors='ignore')
                error_lines = []
                keywords = ['error', 'Error', 'invalid', 'failed', 'Unable', 'not found', 'does not']
                for line in stderr_text.split('\n'):
                    if any(kw.lower() in line.lower() for kw in keywords):
                        error_lines.append(line.strip())
                if error_lines:
                    error_msg = '\n'.join(error_lines[-3:])
                    print(f"   错误信息: {error_msg[:500]}")
                else:
                    lines = stderr_text.strip().split('\n')
                    if lines:
                        print(f"   错误信息: {lines[-1][:200]}")
            except:
                pass
            return False

        print(f"   OK 音频提取完成")
        return True

    except Exception as e:
        print(f"   错误：提取音频时发生异常: {e}")
        return False


def transcribe_audio(
    audio_path: str,
    model_path: str,
    device: str = "auto",
    language: Optional[str] = None,
    verbose: bool = True
) -> Tuple[List[SubtitleSegment], float, float]:
    """使用 Faster-Whisper 进行音频转录"""
    global whisper_model

    if not os.path.exists(audio_path):
        print(f"   ❌ 音频文件不存在: {audio_path}")
        raise FileNotFoundError(f"音频文件不存在: {audio_path}")

    start_time = time.time()

    if not faster_whisper:
        if not load_dependencies():
            raise ImportError("依赖库未加载")

    if device == "auto":
        if _CUDA_FORCE_CPU:
            # GPU 架构不被当前 CUDA 支持（如 GTX 960 sm_52 + CUDA 12），
            # 直接走 CPU，避免加载模型时才崩溃
            if verbose and _GPU_INFO:
                name, major, minor = _GPU_INFO
                print(f"   ⚠️ GPU {name} (sm_{major}{minor}) 在当前 CUDA 下无 kernel，回退 CPU")
            device = "cpu"
        elif ctranslate2 and ctranslate2.get_cuda_device_count() > 0:
            device = "cuda"
        else:
            device = "cpu"

    # 仅首次调用时加载模型，后续复用
    if whisper_model is None:
        if verbose:
            print(f"\n    正在加载 Whisper 模型 (设备: {device})...")
            print(f"   模型路径: {model_path}")
        try:
            whisper_model = faster_whisper.WhisperModel(
                model_path,
                device=device,
                compute_type="int8" if device == "cpu" else "float16"
            )
        except Exception as e:
            print(f"错误：加载模型失败: {e}")
            raise

    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "json", audio_path],
            capture_output=True,
            encoding='utf-8',
            errors='ignore'
        )
        audio_duration = 0
        if result.returncode == 0:
            data = json.loads(result.stdout)
            audio_duration = float(data.get("format", {}).get("duration", 0))
    except Exception:
        audio_duration = 0

    if verbose:
        print(f"   音频时长: {format_timestamp(audio_duration)} ({audio_duration:.1f}秒)")
        print(f"   正在转录音频...")

    try:
        segments, info = whisper_model.transcribe(
            audio_path,
            language=language,
            task="transcribe",
            beam_size=5,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters=dict(
                min_silence_duration_ms=2000,
                threshold=0.5,
                min_speech_duration_ms=250,
                speech_pad_ms=400
            ),
            condition_on_previous_text=True,
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
            temperature=0.0,
        )

        result_segments = []
        for seg in segments:
            text = post_process_transcript(seg.text)
            if text:
                result_segments.append(SubtitleSegment(
                    start=seg.start,
                    end=seg.end,
                    text=text
                ))

        transcription_time = time.time() - start_time

        if verbose:
            print(f"   OK 转录完成！")
            print(f"   检测到语言: {LANGUAGE_NAMES.get(info.language, info.language)} ({info.language})")
            print(f"   生成 {len(result_segments)} 个片段")
            print(f"   转录耗时: {transcription_time:.1f}秒")

        return result_segments, audio_duration, transcription_time

    except Exception as e:
        print(f"错误：转录失败: {e}")
        raise


def generate_srt(segments: List[SubtitleSegment], output_path: str) -> bool:
    """生成 SRT 格式字幕文件"""
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            for i, seg in enumerate(segments, 1):
                start = format_timestamp(seg.start, "srt")
                end = format_timestamp(seg.end, "srt")
                f.write(f"{i}\n")
                f.write(f"{start} --> {end}\n")
                f.write(f"{seg.text}\n")
                f.write("\n")
        return True
    except Exception as e:
        print(f"生成 SRT 文件失败: {e}")
        return False


def generate_vtt(segments: List[SubtitleSegment], output_path: str) -> bool:
    """生成 WebVTT 格式字幕文件"""
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("WEBVTT\n\n")
            for seg in segments:
                start = format_timestamp(seg.start, "vtt")
                end = format_timestamp(seg.end, "vtt")
                f.write(f"{start} --> {end}\n")
                f.write(f"{seg.text}\n\n")
        return True
    except Exception as e:
        print(f"生成 VTT 文件失败: {e}")
        return False


def generate_ass(segments: List[SubtitleSegment], output_path: str) -> bool:
    """生成 ASS 格式字幕文件"""
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("[Script Info]\n")
            f.write("Title: Generated by auto-subtitles\n")
            f.write("ScriptType: v4.00+\n")
            f.write("Collisions: Normal\n")
            f.write("PlayDepth: 0\n\n")
            f.write("[V4+ Styles]\n")
            f.write("Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
                   "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
                   "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
                   "Alignment, MarginL, MarginR, MarginV, Encoding\n")
            f.write("Style: Default,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,"
                   "0,0,0,0,100,100,0,0,1,2,2,2,10,10,10,1\n\n")
            f.write("[Events]\n")
            f.write("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
            for seg in segments:
                start = format_timestamp(seg.start, "ass")
                end = format_timestamp(seg.end, "ass")
                text = seg.text.replace('\n', '\\N')
                f.write(f"Dialogue: 0,{start},{end},Default,,0,0,0,,{text}\n")
        return True
    except Exception as e:
        print(f"生成 ASS 文件失败: {e}")
        return False


def generate_txt(segments: List[SubtitleSegment], output_path: str) -> bool:
    """生成纯文本格式字幕文件"""
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            for seg in segments:
                f.write(f"{seg.text}\n")
        return True
    except Exception as e:
        print(f"生成 TXT 文件失败: {e}")
        return False


def generate_json(segments: List[SubtitleSegment], output_path: str) -> bool:
    """生成 JSON 格式字幕文件"""
    try:
        data = {
            "segments": [
                {
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text
                }
                for seg in segments
            ]
        }
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        print(f"生成 JSON 文件失败: {e}")
        return False


def generate_output(segments: List[SubtitleSegment], output_path: str, fmt: str = "srt") -> bool:
    """根据格式生成字幕文件"""
    fmt = fmt.lower()
    generators = {
        "srt": generate_srt,
        "vtt": generate_vtt,
        "ass": generate_ass,
        "txt": generate_txt,
        "json": generate_json,
    }
    generator = generators.get(fmt, generate_srt)
    success = generator(segments, output_path)
    if success:
        print(f"   OK 已保存: {output_path}")
    return success


def get_media_files(directory: str) -> List[Path]:
    """递归获取目录下所有音频和视频文件"""
    video_extensions = [
        ".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".wmv", ".m4v",
        ".mpg", ".mpeg", ".3gp", ".ts", ".mts", ".m2ts", ".ogv"
    ]
    audio_extensions = [
        ".wav", ".mp3", ".flac", ".aac", ".ogg", ".m4a", ".wma", ".opus",
        ".alac", ".ape", ".dts", ".dsf", ".tak", ".wv", ".mp2"
    ]

    all_files = []
    directory_path = Path(directory)

    for ext in video_extensions + audio_extensions:
        all_files.extend(directory_path.rglob(f"*{ext}"))
        all_files.extend(directory_path.rglob(f"*{ext.upper()}"))

    return sorted(set(all_files))


def process_single_file(
    file_path: Path,
    model_path: str,
    language: Optional[str],
    output_format: str = "srt",
    verbose: bool = True,
    subtitle_log: Optional[SubtitleLog] = None
) -> bool:
    """处理单个音频或视频文件"""
    if not file_path.exists():
        error_msg = f"文件不存在: {file_path}"
        if verbose:
            print(f"\n{'='*60}")
            print(f"跳过: {file_path.name}")
            print(f"{'='*60}")
            print(f"   ❌ {error_msg}")
        if subtitle_log:
            subtitle_log.set_status(str(file_path), 'failed', error_msg)
        return False

    output_path = file_path.with_suffix(f".{output_format}")
    if output_path.exists():
        if verbose:
            print(f"\n{'='*60}")
            print(f"跳过: {file_path.name}")
            print(f"{'='*60}")
            print(f"   ⏭️ 已存在字幕文件: {output_path.name}")
        if subtitle_log:
            subtitle_log.set_status(str(file_path), 'success')
        return True

    if subtitle_log and subtitle_log.is_failed(str(file_path)):
        if verbose:
            print(f"\n{'='*60}")
            print(f"跳过: {file_path.name}")
            print(f"{'='*60}")
            print(f"   ⏭️ 之前处理失败，已跳过")
        return True

    if subtitle_log and subtitle_log.is_success(str(file_path)):
        if verbose:
            print(f"\n{'='*60}")
            print(f"跳过: {file_path.name}")
            print(f"{'='*60}")
            print(f"   ⏭️ 之前已处理成功，已跳过")
        return True

    if verbose:
        print(f"\n{'='*60}")
        print(f"处理: {file_path.name}")
        print(f"{'='*60}")

    process_start_time = time.time()

    if not check_ffmpeg():
        error_msg = "FFmpeg 未安装"
        if verbose:
            print(f"错误：{error_msg}")
            print(f"⏱️ 总耗时: {time.time() - process_start_time:.1f}秒")
        if subtitle_log:
            subtitle_log.set_status(str(file_path), 'failed', error_msg)
        return False

    with tempfile.TemporaryDirectory() as temp_dir:
        audio_path = os.path.join(temp_dir, "audio.wav")

        if not extract_audio(str(file_path), audio_path):
            error_msg = "提取音频失败"
            if verbose:
                print(f"错误：{error_msg}")
                print(f"⏱️ 总耗时: {time.time() - process_start_time:.1f}秒")
            if subtitle_log:
                subtitle_log.set_status(str(file_path), 'failed', error_msg)
            return False

        try:
            segments, audio_duration, transcription_time = transcribe_audio(
                audio_path,
                model_path=model_path,
                language=language,
                device="auto",
                verbose=verbose
            )
        except Exception as e:
            error_msg = f"转录失败: {str(e)}"
            if verbose:
                print(f"错误：{error_msg}")
                print(f"⏱️ 总耗时: {time.time() - process_start_time:.1f}秒")
            if subtitle_log:
                subtitle_log.set_status(str(file_path), 'failed', error_msg)
            return False

        if not segments:
            error_msg = "❌未检测到语音"
            if verbose:
                print(f"   {error_msg}")
                print(f"⏱️ 总耗时: {time.time() - process_start_time:.1f}秒")
            if subtitle_log:
                subtitle_log.set_status(str(file_path), 'failed', error_msg)
            return False

        if generate_output(segments, str(output_path), fmt=output_format):
            if verbose:
                print(f"   字幕文件: {output_path}")
                print(f"⏱️ 总耗时: {time.time() - process_start_time:.1f}秒")
            if subtitle_log:
                subtitle_log.set_status(str(file_path), 'success')
            return True
        else:
            error_msg = "生成字幕文件失败"
            if verbose:
                print(f"错误：{error_msg}")
                print(f"⏱️ 总耗时: {time.time() - process_start_time:.1f}秒")
            if subtitle_log:
                subtitle_log.set_status(str(file_path), 'failed', error_msg)
            return False


def generate_subtitles_batch(
    directory: str,
    model_path: str,
    language: Optional[str],
    output_format: str = "srt",
    verbose: bool = True
) -> Tuple[int, int]:
    """批量处理目录下的所有媒体文件"""
    print(f"\n{'#'*60}")
    print(f"批量生成字幕")
    print(f"{'#'*60}")
    print(f"目录: {directory}")
    print(f"语言: {LANGUAGE_NAMES.get(language, '自动检测') if language else '自动检测'}")
    print(f"格式: {output_format}")
    print(f"模型路径: {model_path}")
    print(f"{'#'*60}")

    subtitle_log = SubtitleLog(directory)
    print(f"日志文件: {subtitle_log.log_path}")
    print(f"之前成功: {subtitle_log.get_success_count()} 个")
    print(f"之前失败: {subtitle_log.get_failed_count()} 个")
    print(f"{'#'*60}")

    media_files = get_media_files(directory)

    if not media_files:
        print("未找到任何音频或视频文件")
        return 0, 0

    print(f"\n找到 {len(media_files)} 个媒体文件\n")

    success_count = 0
    fail_count = 0

    for i, file_path in enumerate(media_files, 1):
        print(f"\n[{i}/{len(media_files)}]", end=" ")

        try:
            success = process_single_file(
                file_path,
                model_path=model_path,
                language=language,
                output_format=output_format,
                verbose=verbose,
                subtitle_log=subtitle_log
            )
            if success:
                success_count += 1
            else:
                fail_count += 1
        except Exception as e:
            print(f"错误：处理 {file_path.name} 时发生异常: {e}")
            fail_count += 1

    print(f"\n{'='*60}")
    print(f"批量处理完成")
    print(f"{'='*60}")
    print(f"成功: {success_count}")
    print(f"失败: {fail_count}")
    print(f"总计处理: {success_count + fail_count}")
    print(f"{'='*60}")

    return success_count, fail_count


def select_language_interactive() -> str:
    """交互式选择语言"""
    QUICK_LANGUAGES = [
        ("auto", "自动检测"),
        ("zh", "中文"),
        ("en", "英文"),
        ("ja", "日语"),
        ("other", "其它语言..."),
    ]

    print("\n" + "=" * 50)
    print("选择音频语言")
    print("=" * 50)

    for i, (code, name) in enumerate(QUICK_LANGUAGES, 1):
        print(f"  {i}. {name}")

    print("  0. 返回上级")
    print("=" * 50)

    while True:
        choice = input("\n请输入选项编号 (0-5，默认1): ").strip() or "1"

        if choice == "0":
            print("已取消操作")
            raise SystemExit(0)
        elif choice == "5":
            return select_other_language()
        elif choice in ["1", "2", "3", "4"]:
            return QUICK_LANGUAGES[int(choice) - 1][0]
        else:
            print("无效选项，请重新输入")


def select_other_language() -> str:
    """从完整语言列表中选择语言"""
    print("\n" + "=" * 50)
    print("选择语言（完整列表）")
    print("=" * 50)

    languages = sorted(LANGUAGE_NAMES.items())
    page_size = 20

    for start in range(0, len(languages), page_size):
        page = languages[start:start + page_size]
        for i, (code, name) in enumerate(page, start + 1):
            print(f"  {i:3d}. {code:<10} {name}")

        print(f"\n  0. 返回上级")

        if start + page_size < len(languages):
            more = input("\n按回车继续查看更多，或输入编号选择: ").strip()
            if more == "0":
                print("返回上级菜单")
                return select_language_interactive()
            elif more and more.isdigit():
                idx = int(more) - 1
                if 0 <= idx < len(languages):
                    return languages[idx][0]
            elif more == "":
                continue

    print("\n" + "=" * 50)
    print("最终选择")
    print("=" * 50)

    while True:
        choice = input("请输入语言编号（输入0返回上级）: ").strip()
        if choice == "0":
            print("返回上级菜单")
            return select_language_interactive()
        elif choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(languages):
                return languages[idx][0]
        elif choice == "":
            print("请输入有效的编号")
        else:
            print("无效选项，请重新输入")


def select_output_format(config: Optional[Dict[str, str]] = None) -> str:
    """选择输出格式"""
    # 从配置中读取默认格式
    default_format = 'srt'
    if config and 'output_format' in config:
        default_format = config['output_format']

    format_map = {
        "1": "srt",
        "2": "vtt",
        "3": "ass",
        "4": "txt",
        "5": "json"
    }
    # 根据配置值找到对应的选项编号
    default_choice = next(
        (k for k, v in format_map.items() if v == default_format),
        "1"
    )

    print("\n" + "=" * 50)
    print("选择字幕输出格式")
    print("=" * 50)
    print("  1. srt  - 最常用，兼容性最好")
    print("  2. vtt  - WebVTT 格式")
    print("  3. ass  - ASS/SSA 高级字幕格式")
    print("  4. txt  - 纯文本（无时间戳）")
    print("  5. json - JSON 格式")
    print("=" * 50)

    while True:
        choice = input(f"\n请输入选项编号 (1-5，默认{default_choice}): ").strip() or default_choice
        if choice in format_map:
            return format_map[choice]
        print("无效选项，请重新输入")


def load_config(ini_path: str) -> Dict[str, str]:
    """加载 INI 配置文件"""
    config = configparser.ConfigParser()
    config.read(ini_path, encoding='utf-8')

    result = {}

    if 'model' in config:
        result['model_path'] = config['model'].get('path', '')

    if 'settings' in config:
        result['language'] = config['settings'].get('language', 'auto')
        result['output_format'] = config['settings'].get('output_format', 'srt')

    return result


def save_config(ini_path: str, config: Dict[str, str]):
    """保存配置到 INI 文件"""
    parser = configparser.ConfigParser()

    if 'model_path' in config:
        parser['model'] = {
            'path': config['model_path']
        }

    if 'language' in config or 'output_format' in config:
        parser['settings'] = {}
        if 'language' in config:
            parser['settings']['language'] = config['language']
        if 'output_format' in config:
            parser['settings']['output_format'] = config['output_format']

    with open(ini_path, 'w', encoding='utf-8') as f:
        parser.write(f)


def main():
    """主函数"""
    print("=" * 60)
    print("独立字幕生成工具")
    print("=" * 60)

    ini_path = os.path.join(exe_dir, 'config.ini')
    print(f"配置文件路径: {ini_path}")

    # 加载配置
    config = load_config(ini_path)
    model_path = config.get('model_path', '')

    # 检查配置
    if not model_path or not os.path.exists(model_path):
        # 默认模型路径（相对于 exe 所在目录）
        default_model_path = os.path.join(exe_dir, 'models', 'models--Systran--faster-whisper-large-v3')

        # 先检测默认模型路径是否存在
        if os.path.exists(default_model_path):
            model_path = default_model_path
            config['model_path'] = model_path
            save_config(ini_path, config)
            print(f"已自动检测到模型路径: {model_path}")
        else:
            print("\n⚠️  未找到有效的模型路径配置")
            print(f"默认模型路径: {default_model_path}")
            print("按回车使用默认路径，或输入自定义路径")
            print()

            # 交互式输入模型路径
            while True:
                user_input = input("请输入 Whisper 模型目录路径: ").strip()
                if not user_input:
                    # 回车使用默认路径
                    model_path = default_model_path
                else:
                    # 处理相对路径（相对于 exe 所在目录）
                    if not os.path.isabs(user_input):
                        model_path = os.path.join(exe_dir, user_input)
                    else:
                        model_path = user_input

                if not os.path.exists(model_path):
                    print(f"路径不存在: {model_path}")
                    continue
                break

            # 保存配置
            config['model_path'] = model_path
            save_config(ini_path, config)
            print(f"配置已保存到: {ini_path}")

    # 输入处理目录
    directory = input("\n请输入要处理的目录路径: ").strip()
    while not directory or not os.path.isdir(directory):
        if not directory:
            print("目录路径不能为空")
        else:
            print(f"目录不存在: {directory}")
        directory = input("请重新输入目录路径: ").strip()

    # 选择语言
    language = select_language_interactive()
    if language == "auto":
        language = None

    lang_display = LANGUAGE_NAMES.get(language, "自动检测") if language else "自动检测"
    print(f"\n已选择语言: {lang_display}")

    # 选择输出格式
    output_format = select_output_format(config)
    print(f"已选择格式: {output_format}")

    print("\n" + "=" * 60)
    confirm = input("是否开始处理？(Y/N，默认Y): ").strip().lower() or "y"
    if confirm not in ('y', 'yes'):
        print("已取消操作")
        return

    # 保存当前设置到配置文件
    config['language'] = language or 'auto'
    config['output_format'] = output_format
    save_config(ini_path, config)

    # 开始处理
    generate_subtitles_batch(
        directory=directory,
        model_path=model_path,
        language=language,
        output_format=output_format,
        verbose=True
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n程序已中断")
    except Exception as e:
        print(f"\n发生错误: {e}")
        import traceback
        traceback.print_exc()
    input("\n按回车退出...")