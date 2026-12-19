# -*- coding: utf-8 -*-
"""字幕生成工具模块 - 使用本地AI从视频/音频生成字幕文件"""
import os
import subprocess

# 在导入 torch / faster-whisper / onnxruntime 之前设置环境变量，
# 解决 Windows 下 libiomp5md.dll 被多次加载导致的 OMP Error #15
# （PyTorch 与 onnxruntime 各自静态链接了一份 OpenMP 运行时）
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


# GPU 运行时状态：架构不兼容时强制走 CPU，避免 cudaErrorNoKernelImageForDevice
_CUDA_FORCE_CPU = False
_GPU_INFO = None  # (name, major, minor) 或 None


def _query_gpu_compute_cap():
    """通过 nvidia-smi 查询 GPU 名称与 compute capability。

    Returns:
        (name, major, minor) 或 None（无 GPU / 查询失败）
    """
    try:
        result = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=name,compute_cap",
             "--format=csv,noheader,nounits"],
            capture_output=True,
            encoding="utf-8",
            errors="ignore",
            timeout=5,
        )
        if result.returncode != 0 or not result.stdout.strip():
            return None
        line = result.stdout.strip().splitlines()[0]
        # 格式: "NVIDIA GeForce RTX 3080, 8.6"
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            return None
        name = parts[0]
        cap_parts = parts[1].split(".")
        major = int(cap_parts[0])
        minor = int(cap_parts[1]) if len(cap_parts) > 1 else 0
        return (name, major, minor)
    except Exception:
        return None


def _setup_cuda_runtime():
    """配置 CUDA 运行时环境，兼容 GTX 960 ~ RTX 50 系列显卡。

    做两件事（必须在导入 torch / ctranslate2 / faster_whisper 之前调用）：
      1. 选定系统已安装的 CUDA toolkit，把其 bin 目录前置到 PATH、
         CUDA_PATH 指向它，避免多版本 CUDA 共存时加载到错误 DLL
         （例如 CTranslate2 4.x wheel 基于 CUDA 12.x 编译，但系统
         CUDA_PATH 指向 13.x 时会触发 cudaErrorNoKernelImageForDevice）。
         优先级：CUDA 12.x（CTranslate2 4.x 目标版本，12.8 起支持
         Blackwell sm_120）> CUDA 11.x（配合旧版 ctranslate2 3.x，
         支持 Maxwell/Kepler）。
      2. 检测 GPU compute capability，若架构不被所选 CUDA 支持
         （如 GTX 960 = sm_52 在 CUDA 12 下无 kernel image），
         置 _CUDA_FORCE_CPU=True，由 transcribe_audio 回退 CPU。
    """
    global _CUDA_FORCE_CPU, _GPU_INFO

    _GPU_INFO = _query_gpu_compute_cap()

    cuda_root = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
    if not os.path.isdir(cuda_root):
        # 系统未装 CUDA toolkit（如独立发布包自带 CUDA DLL），
        # 仅做 GPU 架构兼容性判断
        _decide_force_cpu(preferred_major=None)
        return

    # 扫描所有已安装的 CUDA 版本
    versions = []  # [(major, minor, bin_dir), ...]
    for name in os.listdir(cuda_root):
        if not name.startswith("v"):
            continue
        parts = name[1:].split(".")
        if len(parts) < 2:
            continue
        try:
            major, minor = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        bin_dir = os.path.join(cuda_root, name, "bin")
        if os.path.isdir(bin_dir):
            versions.append((major, minor, bin_dir))

    # CTranslate2 4.x wheel 基于 CUDA 12.x 编译 → 优先 12.x
    cuda12 = [v for v in versions if v[0] == 12]
    if cuda12:
        cuda12.sort(key=lambda x: (x[0], x[1]), reverse=True)
        chosen = cuda12[0]
    else:
        # 无 12.x 时回退 11.x（老显卡 + 旧版 ctranslate2 场景）
        cuda11 = [v for v in versions if v[0] == 11]
        if cuda11:
            cuda11.sort(key=lambda x: (x[0], x[1]), reverse=True)
            chosen = cuda11[0]
        else:
            _decide_force_cpu(preferred_major=None)
            return

    _, _, chosen_bin = chosen
    chosen_root = os.path.dirname(chosen_bin)
    chosen_major = chosen[0]

    # 强制 CUDA_PATH + PATH 前置，移除其他 CUDA toolkit bin 路径避免污染
    os.environ["CUDA_PATH"] = chosen_root
    current_path = os.environ.get("PATH", "")
    entries = current_path.split(os.pathsep) if current_path else []
    entries = [p for p in entries
               if not (p.lower().startswith(cuda_root.lower())
                       and os.path.basename(p).lower() == "bin")]
    os.environ["PATH"] = chosen_bin + os.pathsep + os.pathsep.join(entries)

    _decide_force_cpu(preferred_major=chosen_major)


def _decide_force_cpu(preferred_major):
    """根据 GPU 架构与所选 CUDA 大版本决定是否强制 CPU。

    CUDA 12.0 起移除了 sm_35/37/50/52/53（Kepler、第一代 Maxwell），
    因此 GTX 960 (sm_52) 在 CUDA 12 下无 GPU kernel，必须回退 CPU。
    CUDA 11.x 仍支持 sm_52，故仅当 12.x 被选中且 arch < sm_60 时回退。
    """
    global _CUDA_FORCE_CPU
    if _GPU_INFO is None:
        # 查不到 GPU 信息（如 nvidia-smi 不可用），不强制 CPU，
        # 让运行时自行尝试，失败再由上层处理
        _CUDA_FORCE_CPU = False
        return

    _, major, minor = _GPU_INFO
    if preferred_major == 12 and (major, minor) < (6, 0):
        # sm < 60（Maxwell 及更早）在 CUDA 12 下无 kernel image
        _CUDA_FORCE_CPU = True
    else:
        _CUDA_FORCE_CPU = False


_setup_cuda_runtime()

import sys
import json
import time
import signal
import tempfile
import re
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

try:
    from tools.subtitle_filter import clean_segments, load_filter_config
except ImportError:  # 以单文件方式导入 tools 目录时
    from subtitle_filter import clean_segments, load_filter_config

# faster_whisper 将在需要时进行懒加载，避免模块导入时崩溃主程序

# 缓存已加载的 Whisper 模型，避免批量处理时重复加载
_whisper_model_cache = {}
_faster_whisper_module = None

# 全局变量用于信号处理
interrupted = False

def signal_handler(signum, frame):
    """处理中断信号，实现优雅退出"""
    global interrupted
    interrupted = True
    print("\n⚠️  已中断！正在清理...")
    sys.exit(1)

# 设置信号处理
signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


# ==================== 日志系统 ====================

class SubtitleLog:
    """字幕生成日志管理类"""
    
    LOG_FILE = ".subtitle_log.json"
    
    def __init__(self, directory: str):
        """初始化日志系统
        
        Args:
            directory: 日志文件所在目录
        """
        self.log_path = Path(directory) / self.LOG_FILE
        self.data = self._load()
    
    def _load(self) -> Dict[str, Dict]:
        """加载日志文件"""
        if self.log_path.exists():
            try:
                with open(self.log_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}
    
    def _save(self):
        """保存日志文件"""
        try:
            with open(self.log_path, 'w', encoding='utf-8') as f:
                json.dump(self.data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"警告：保存日志失败: {e}")
    
    def get_status(self, video_path: str) -> Optional[str]:
        """获取视频文件的处理状态
        
        Args:
            video_path: 视频文件的绝对路径
            
        Returns:
            status: 'success'（成功）、'failed'（失败）或 None（未处理）
        """
        key = os.path.abspath(video_path)
        entry = self.data.get(key)
        return entry.get('status') if entry else None
    
    def set_status(self, video_path: str, status: str, error_msg: str = ""):
        """设置视频文件的处理状态
        
        Args:
            video_path: 视频文件的绝对路径
            status: 'success' 或 'failed'
            error_msg: 失败时的错误信息
        """
        key = os.path.abspath(video_path)
        self.data[key] = {
            'status': status,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'error': error_msg
        }
        self._save()
    
    def is_failed(self, video_path: str) -> bool:
        """检查视频是否之前处理失败
        
        Args:
            video_path: 视频文件的绝对路径
            
        Returns:
            True 表示之前处理失败，应跳过
        """
        return self.get_status(video_path) == 'failed'
    
    def is_success(self, video_path: str) -> bool:
        """检查视频是否之前处理成功
        
        Args:
            video_path: 视频文件的绝对路径
            
        Returns:
            True 表示之前处理成功，应跳过
        """
        return self.get_status(video_path) == 'success'
    
    def get_failed_count(self) -> int:
        """获取失败记录数量"""
        return sum(1 for entry in self.data.values() if entry.get('status') == 'failed')
    
    def get_success_count(self) -> int:
        """获取成功记录数量"""
        return sum(1 for entry in self.data.values() if entry.get('status') == 'success')


@dataclass
class SubtitleSegment:
    """字幕片段数据类"""
    start: float  # 开始时间（秒）
    end: float    # 结束时间（秒）
    text: str     # 文本内容
    # 画面文字归一化坐标 (x1, y1, x2, y2)；有值时 ASS 按原位置/字号输出
    box: Optional[tuple] = None
    # 横排多行字幕每一行的原始归一化框；用于还原原字幕的左/右对齐关系
    line_boxes: Optional[list] = None


# 语言名称映射（用于显示）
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


def print_supported_languages():
    """打印支持的语言列表"""
    print("\n" + "="*60)
    print("支持的语言 (Whisper)")
    print("="*60)
    print(f"{'代码':<10} {'语言名称':<20}")
    print("-"*30)
    for code in sorted(LANGUAGE_NAMES.keys()):
        print(f"{code:<10} {LANGUAGE_NAMES[code]:<20}")
    print("-"*30)
    print(f"总计: {len(LANGUAGE_NAMES)} 种语言")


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
    """格式化时间戳
    
    Args:
        seconds: 秒数
        fmt: 格式类型 (srt, vtt, ass)
    
    Returns:
        格式化的时间戳字符串
    """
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
    
    # 移除多余空格
    text = re.sub(r'\s+', ' ', text).strip()
    
    # 在标点符号后添加空格（如果缺失）
    text = re.sub(r'([.!?,;:])([^\s])', r'\1 \2', text)
    
    # 修复常见错误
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
    """从视频或音频文件中提取音频
    
    Args:
        input_path: 输入文件路径
        output_path: 输出音频文件路径
    
    Returns:
        成功返回 True，失败返回 False
    """
    # 检查输入文件是否存在
    if not os.path.exists(input_path):
        print(f"   ❌ 输入文件不存在: {input_path}")
        return False
    
    print(f"   正在提取音频...")
    
    try:
        # 使用 ffmpeg 提取音频
        cmd = [
            "ffmpeg",
            "-y",  # 覆盖输出文件
            "-i", input_path,
            "-vn",  # 禁用视频
            "-acodec", "pcm_s16le",  # 音频编码
            "-ar", "16000",  # 采样率 16kHz
            "-ac", "1",  # 单声道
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
                # 提取真正的错误信息（搜索关键词行）
                stderr_text = result.stderr if isinstance(result.stderr, str) else result.stderr.decode('utf-8', errors='ignore')
                error_lines = []
                keywords = ['error', 'Error', 'invalid', 'failed', 'Unable', 'not found', 'does not']
                for line in stderr_text.split('\n'):
                    if any(kw.lower() in line.lower() for kw in keywords):
                        error_lines.append(line.strip())
                
                if error_lines:
                    # 显示最后几条错误信息
                    error_msg = '\n'.join(error_lines[-3:])
                    print(f"   错误信息: {error_msg[:500]}")
                else:
                    # 如果没找到关键词，显示 stderr 的最后部分
                    lines = stderr_text.strip().split('\n')
                    if lines:
                        print(f"   错误信息: {lines[-1][:200]}")
            except:
                pass
            return False
        
        print(f"   ✅ 音频提取完成")
        return True
        
    except Exception as e:
        print(f"   错误：提取音频时发生异常: {e}")
        return False


def transcribe_audio(
    audio_path: str,
    model_size: str = "medium",
    device: str = "auto",
    language: Optional[str] = None,
    task: str = "transcribe",
    verbose: bool = True,
    vad_min_silence_duration_ms: int = 2000,
    vad_threshold: float = 0.5,
    condition_on_previous_text: bool = True,
    no_speech_threshold: float = 0.6,
    log_prob_threshold: float = -1.0,
    temperature: float = 0.0,
    vad_min_speech_duration_ms: int = 250,
    vad_speech_pad_ms: int = 400
) -> Tuple[List[SubtitleSegment], float, float]:
    """使用 Faster-Whisper 进行音频转录
    
    Args:
        audio_path: 音频文件路径
        model_size: 模型大小 (tiny, base, small, medium, large-v3)
        device: 设备 (auto, cpu, cuda)
        language: 语言代码，如果为 None 则自动检测
        task: 任务类型 (transcribe 或 translate)
        verbose: 是否打印详细信息
        vad_*: VAD 参数
    
    Returns:
        (segments, audio_duration, transcription_time)
    """
    # 检查音频文件是否存在
    if not os.path.exists(audio_path):
        print(f"   ❌ 音频文件不存在: {audio_path}")
        raise FileNotFoundError(f"音频文件不存在: {audio_path}")
    
    start_time = time.time()
    
    # 懒加载 faster_whisper 模块（仅首次调用时导入）
    global _faster_whisper_module
    if _faster_whisper_module is None:
        try:
            from faster_whisper import WhisperModel
            _faster_whisper_module = WhisperModel
        except ImportError:
            print("错误：faster-whisper 未安装。")
            print("请使用以下命令安装：pip install faster-whisper")
            raise ImportError("faster-whisper 未安装")
    WhisperModel = _faster_whisper_module
    
    # 自动选择设备
    if device == "auto":
        if _CUDA_FORCE_CPU:
            # GPU 架构不被当前 CUDA 支持（如 GTX 960 sm_52 + CUDA 12），
            # 直接走 CPU，避免加载模型时才崩溃
            if verbose and _GPU_INFO:
                name, major, minor = _GPU_INFO
                print(f"   ⚠️ GPU {name} (sm_{major}{minor}) 在当前 CUDA 下无 kernel，回退 CPU")
            device = "cpu"
        else:
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
    
    # 使用缓存的模型，避免批量处理时重复加载
    # 缓存键：(model_size, device, compute_type)
    compute_type = "int8" if device == "cpu" else "float16"
    cache_key = (model_size, device, compute_type)
    
    if cache_key not in _whisper_model_cache:
        if verbose:
            print(f"\n🚀 正在加载 Whisper {model_size} 模型 (设备: {device})...")
        try:
            _whisper_model_cache[cache_key] = WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type
            )
        except Exception as e:
            print(f"错误：加载模型失败: {e}")
            raise
    else:
        if verbose:
            print(f"\n⚡ 使用已加载的 Whisper {model_size} 模型 (设备: {device})...")
    
    model = _whisper_model_cache[cache_key]
    
    # 获取音频时长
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
    
    # 运行转录
    try:
        segments, info = model.transcribe(
            audio_path,
            language=language,
            task=task,
            beam_size=5,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters=dict(
                min_silence_duration_ms=vad_min_silence_duration_ms,
                threshold=vad_threshold,
                min_speech_duration_ms=vad_min_speech_duration_ms,
                speech_pad_ms=vad_speech_pad_ms
            ),
            condition_on_previous_text=condition_on_previous_text,
            no_speech_threshold=no_speech_threshold,
            log_prob_threshold=log_prob_threshold,
            temperature=temperature,
        )
        
        # 收集结果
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
            print(f"   ✅ 转录完成！")
            print(f"   检测到语言: {LANGUAGE_NAMES.get(info.language, info.language)} ({info.language})")
            print(f"   生成 {len(result_segments)} 个片段")
            print(f"   转录耗时: {transcription_time:.1f}秒")
        
        return result_segments, audio_duration, transcription_time
        
    except Exception as e:
        print(f"错误：转录失败: {e}")
        raise


def parse_timestamp(timestamp: str) -> float:
    """解析 SRT 时间戳
    
    Args:
        timestamp: 时间戳字符串 (HH:MM:SS,mmm)
    
    Returns:
        秒数
    """
    match = re.match(r'(\d{2}):(\d{2}):(\d{2})[,.](\d{3})', timestamp)
    if not match:
        return 0.0
    hours, minutes, seconds, millis = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds) + int(millis) / 1000


def parse_srt(srt_path: Path) -> Optional[List[SubtitleSegment]]:
    """解析 SRT 文件
    
    Args:
        srt_path: SRT 文件路径
    
    Returns:
        字幕片段列表，失败返回 None
    """
    try:
        segments = []
        with open(srt_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 按空行分割
        blocks = re.split(r'\n\s*\n', content.strip())
        
        for block in blocks:
            lines = block.strip().split('\n')
            if len(lines) < 3:
                continue
            
            # 解析时间行
            time_match = re.match(
                r'(\d{2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,.]\d{3})',
                lines[1]
            )
            if not time_match:
                continue
            
            start = parse_timestamp(time_match.group(1))
            end = parse_timestamp(time_match.group(2))
            text = '\n'.join(lines[2:])  # 支持多行字幕
            
            segments.append(SubtitleSegment(start=start, end=end, text=text))
        
        return segments if segments else None
        
    except Exception as e:
        print(f"解析 SRT 文件失败: {e}")
        return None


def get_potential_output_paths(input_path: Path, args) -> List[Path]:
    """获取潜在输出路径列表
    
    Args:
        input_path: 输入文件路径
        args: 命令行参数
    
    Returns:
        可能的输出文件路径列表
    """
    outputs = []
    formats = [".srt", ".vtt", ".ass", ".sub", ".txt", ".json"]
    
    for fmt in formats:
        outputs.append(input_path.with_suffix(fmt))
    
    return outputs


def _ffprobe_executable() -> str:
    """找到可用的 ffprobe：环境变量 > PATH > 程序自带 bin 目录。"""
    import shutil

    env_path = os.environ.get("FFPROBE_PATH", "").strip()
    if env_path and os.path.isfile(env_path):
        return env_path
    candidates = []
    found = shutil.which("ffprobe")
    if found:
        candidates.append(found)
    here = Path(__file__).resolve().parent
    candidates += [
        here.parent / "bin" / "ffprobe.exe",
        here / "bin" / "ffprobe.exe",
        Path(sys.executable).resolve().parent / "bin" / "ffprobe.exe",
    ]
    for candidate in candidates:
        if Path(candidate).is_file():
            return str(candidate)
    return "ffprobe"


def detect_fps(input_path: str) -> float:
    """检测视频帧率
    
    Args:
        input_path: 视频文件路径
    
    Returns:
        帧率（默认 25.0）
    """
    try:
        result = subprocess.run(
            [_ffprobe_executable(), "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=r_frame_rate", "-of", "json", input_path],
            capture_output=True,
            encoding='utf-8',
            errors='ignore',
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        
        if result.returncode == 0:
            data = json.loads(result.stdout)
            fps_str = data.get("streams", [{}])[0].get("r_frame_rate", "25/1")
            if '/' in fps_str:
                num, denom = map(float, fps_str.split('/'))
                return num / denom if denom != 0 else 25.0
        
    except Exception:
        pass
    
    return 25.0


def detect_video_size(input_path: str) -> Optional[tuple[int, int]]:
    """探测视频真实显示宽高（处理旋转元数据），失败返回 None。

    ASS/SSA 的 PlayResX/PlayResY 必须等于视频真实分辨率，否则播放器会把
    字号按比例拉伸（例如把 1920×1080 画布套到 2160×3840 竖屏视频上，
    字幕会被放大数倍、位置错乱甚至超出屏幕）。
    """
    try:
        result = subprocess.run(
            [_ffprobe_executable(), "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height:stream_tags=rotate:stream_side_data=rotation",
             "-of", "json", input_path],
            capture_output=True,
            encoding="utf-8",
            errors="ignore",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode != 0:
            return None
        data = json.loads(result.stdout or "{}")
        streams = data.get("streams") or []
        if not streams:
            return None
        stream = streams[0]
        width, height = int(stream.get("width") or 0), int(stream.get("height") or 0)
        if width <= 0 or height <= 0:
            return None
        rotation = 0
        tags = stream.get("tags") or {}
        if tags.get("rotate") is not None:
            try:
                rotation = int(float(tags.get("rotate")))
            except (TypeError, ValueError):
                rotation = 0
        for side_data in stream.get("side_data_list") or []:
            if side_data.get("rotation") is not None:
                try:
                    rotation = int(float(side_data.get("rotation")))
                except (TypeError, ValueError):
                    pass
        if abs(rotation) % 180 == 90:
            width, height = height, width
        return width, height
    except Exception:
        return None


def check_existing_subtitles(input_path: str) -> bool:
    """检查输入文件是否包含字幕流
    
    Args:
        input_path: 输入文件路径
    
    Returns:
        是否包含字幕流
    """
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "s",
             "-show_entries", "stream=index:codec_type", "-of", "json", input_path],
            capture_output=True,
            encoding='utf-8',
            errors='ignore'
        )
        
        if result.returncode == 0:
            data = json.loads(result.stdout)
            streams = data.get("streams", [])
            return any(s.get("codec_type") == "subtitle" for s in streams)
        
    except Exception:
        pass
    
    return False


def extract_subtitle(input_path: str, output_path: str) -> bool:
    """从视频文件中提取字幕流
    
    Args:
        input_path: 输入视频路径
        output_path: 输出字幕文件路径
    
    Returns:
        成功返回 True
    """
    try:
        ext = Path(output_path).suffix.lower()
        
        if ext == ".srt":
            codec = "srt"
        elif ext == ".vtt":
            codec = "webvtt"
        elif ext == ".ass" or ext == ".ssa":
            codec = "ass"
        else:
            codec = "srt"
        
        cmd = [
            "ffmpeg", "-y",
            "-i", input_path,
            "-map", "0:s:0",
            "-c:s", codec,
            output_path
        ]
        
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding='utf-8',
            errors='ignore'
        )
        
        return result.returncode == 0
        
    except Exception:
        return False


# ==================== 字幕格式生成函数 ====================

def generate_srt(segments: List[SubtitleSegment], output_path: str) -> bool:
    """生成 SRT 格式字幕文件
    
    Args:
        segments: 字幕片段列表
        output_path: 输出文件路径
    
    Returns:
        成功返回 True
    """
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


def _escape_ass_text(value: str) -> str:
    """隔离正文中的 ASS 控制符与换行。"""
    import unicodedata

    text = str(value).replace('\r\n', '\n').replace('\r', '\n')
    # 零宽字符隔开反斜线与 N/n/h，防止字面文本被 libass 当作转义
    text = text.replace('\\', '\\\u2060').replace('{', '\\{').replace('}', '\\}')
    return text.replace('\n', '\\N')


def _ass_char_units(char: str) -> float:
    """单个字符的相对宽度单位（CJK 全角 1.0，西文约 0.54，空格 0.3）。"""
    import unicodedata

    if char.isspace():
        return 0.3
    return 1.0 if unicodedata.east_asian_width(char) in ("W", "F") else 0.54


def _ass_text_width(text: str, font_size: float) -> float:
    # libass 实测：全角墨迹宽约 0.75×字号（旧公式 1.04 高估约 38%，会把靠右的
    # 原文字幕错误地 clamp 拉向左侧，导致 AI 横字幕整体偏左）
    return sum(_ass_char_units(char) for char in str(text)) * font_size * 0.75


def _estimate_ass_rect(text: str, font_size: int, cx: float, cy: float) -> tuple[float, float, float, float]:
    """按真实像素画布估算 ASS 事件外接矩形，用于对齐原文字框与防重叠。"""
    lines = str(text).splitlines() or [""]
    width = max(1.0, max(_ass_text_width(line, font_size) for line in lines))
    # libass 的 \N 行距实测约等于 1 倍字号（不是 1.18）；按 1.02 留少量余量
    height = max(1.0, len(lines) * font_size * 1.02)
    return (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2)


def _reposition_ass_rect(cx: float, cy: float, width: float, height: float,
                         start: float, end: float,
                         placed: list[tuple[float, float, tuple[float, float, float, float]]],
                         canvas_w: int = 1920, canvas_h: int = 1080) -> tuple[float, float]:
    """参考 LinguaGacha 的避让思路：同一时间段内与已排字幕重叠时，向上/向下寻找空位。"""
    edge = 14.0
    gap = 8.0

    def clamp_x(value: float) -> float:
        half = min(width / 2, canvas_w / 2 - edge)
        return max(edge + half, min(canvas_w - edge - half, value))

    def clamp_y(value: float) -> float:
        half = min(height / 2, canvas_h / 2 - edge)
        return max(edge + half, min(canvas_h - edge - half, value))

    cx, cy = clamp_x(cx), clamp_y(cy)
    seen: set[tuple[int, int]] = set()
    for _ in range(16):
        key = (round(cx), round(cy))
        if key in seen:
            break
        seen.add(key)
        rect = (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2)
        conflict = None
        for other_start, other_end, other_rect in placed:
            if start < other_end and end > other_start:
                if (rect[0] < other_rect[2] + gap and rect[2] > other_rect[0] - gap
                        and rect[1] < other_rect[3] + gap and rect[3] > other_rect[1] - gap):
                    conflict = other_rect
                    break
        if conflict is None:
            break
        below = conflict[3] + gap + height / 2
        above = conflict[1] - gap - height / 2
        if below + height / 2 <= canvas_h - edge:
            cy = below
        elif above - height / 2 >= edge:
            cy = above
        else:
            break
    return cx, cy


def _ass_vertical_body(raw: str) -> tuple[str, str]:
    """竖排文字转 ASS：每个字符单独一行，返回 (输出文本, 用于估算尺寸的多行文本)。"""
    compact = re.sub(r"\s+", "", str(raw))
    if not compact:
        return "", ""
    escaped_chars = [_escape_ass_text(char) for char in compact]
    display = "\n".join(compact)
    return r"\N".join(escaped_chars), display


def _ass_box_rect(box, width: int, height: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = (max(0.0, min(1.0, float(v))) for v in box)
    return x1 * width, y1 * height, x2 * width, y2 * height


def _rects_overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _vertical_source_columns(raw: str, box_w: float, box_h: float) -> list[str]:
    """竖排原文字列（阅读顺序：右列在前）。

    严格保留 OCR 检测出的原始列结构：每行就是一列，绝不按框宽高自行拆分/合并，
    否则会把原本一列的字幕误拆成两列，或把两列压成一行。
    """
    lines = [re.sub(r"\s+", "", line) for line in str(raw).splitlines()]
    lines = [line for line in lines if line]
    if lines:
        return lines
    compact = re.sub(r"\s+", "", str(raw))
    return [compact] if compact else []


def _ass_font_from_box(raw: str, box, width: int, height: int,
                       line_boxes=None) -> tuple[bool, float]:
    """根据原文字框推算是否为竖排以及原字幕字号（像素）。

    横排：字号 ≈ 字框高度 / 行数 / 0.89（按 libass 实测标定）；
    竖排：字号同时受「字框高度 / 列内字数」和「字框宽度 / 列数」约束；
    列数完全以 OCR 保留的原始行列结构为准。
    """
    x1, y1, x2, y2 = (max(0.0, min(1.0, float(v))) for v in box)
    box_w = max(1.0, (x2 - x1) * width)
    box_h = max(1.0, (y2 - y1) * height)
    compact = re.sub(r"\s+", "", str(raw))
    # 用像素真实宽高判断方向：归一化坐标在竖屏视频中会把竖排误判成横排。
    # 多行有多行框时优先看每一行的方向（竖排列每列偏高、横排每行偏宽）；
    # 单行时按真实框高宽比判断（横排 2 字宽≈2×高，短竖列高≈1.2~2×宽）。
    vertical = False
    if len(compact) >= 2:
        text_lines = [line for line in str(raw).splitlines() if line.strip()]
        if line_boxes and len(text_lines) > 1 and len(line_boxes) == len(text_lines):
            tall = 0
            for lb in line_boxes:
                if not lb or len(lb) != 4:
                    continue
                lw = max(1.0, (float(lb[2]) - float(lb[0])) * width)
                lh = max(1.0, (float(lb[3]) - float(lb[1])) * height)
                if lh > lw * 1.2:
                    tall += 1
            vertical = tall >= (len(line_boxes) + 1) // 2
        elif box_h > box_w * 2.0:
            vertical = True
        elif "\n" not in str(raw) and box_h > box_w * 1.15:
            vertical = True
    if vertical:
        columns_text = _vertical_source_columns(raw, box_w, box_h)
        columns = max(1, len(columns_text))
        max_chars = max(1, max(len(line) for line in columns_text)) if columns_text else 1
        # 实测标定：libass 竖排行距 ≈ 1.0×字号，墨迹高度 ≈ 0.71×字号，
        # OCR 字框是字形墨迹外接框（不是行高）。按“(字数-0.3)×字号 ≈ 框高”
        # 与“列宽 ≈ 0.75×字号/列”反推，才能得到与原字幕一致的字号。
        font_by_height = box_h / max(1.0, max_chars - 0.3)
        font_by_width = box_w / max(0.75, columns - 0.25)
        font = min(font_by_height, font_by_width)
    else:
        lines = [line for line in str(raw).splitlines() if line.strip()] or [str(raw)]
        line_count = max(1, len(lines))
        # 实测标定：横排原字号 48 → OCR 字框高约 42（比例 0.875）；96 → 框高 87。
        font_by_height = box_h / (line_count * 0.89)
        # 字框宽反推字号：libass 全角墨迹宽约 0.75×字号，不受粗描边/艺术字框高差异影响。
        longest = max(lines, key=lambda line: sum(_ass_char_units(char) for char in line))
        units = max(0.5, sum(_ass_char_units(char) for char in longest))
        font_by_width = box_w / (units * 0.75)
        ratio = font_by_width / max(1e-3, font_by_height)
        # 正常文字框（含粗描边导致框偏高）优先用宽度反推；只有框明显比文字宽得多/窄得
        # 离谱（人工框/异常检测）时才退回高度公式。
        font = font_by_width if 0.5 <= ratio <= 1.8 else font_by_height
    return vertical, max(8.0, font)


def _source_column_centers(line_boxes, count: int, width: int) -> Optional[list[float]]:
    """从竖排逐列原始框提取列中心像素 x（按阅读顺序：右列在前）。"""
    if not line_boxes or len(line_boxes) != count:
        return None
    centers: list[float] = []
    for box in line_boxes:
        if not box or len(box) != 4:
            return None
        centers.append((float(box[0]) + float(box[2])) / 2 * width)
    centers.sort(reverse=True)
    return centers


def _horizontal_alignment(raw: str, line_boxes) -> str:
    """根据横排每行原文字框判断对齐方式：left / right / center。"""
    lines = [line for line in str(raw).splitlines() if line.strip()]
    if len(lines) <= 1 or not line_boxes or len(line_boxes) != len(lines):
        return "center"
    x1s: list[float] = []
    x2s: list[float] = []
    centers: list[float] = []
    widths: list[float] = []
    for box in line_boxes:
        if not box or len(box) != 4:
            return "center"
        left, right = float(box[0]), float(box[2])
        if right <= left:
            return "center"
        x1s.append(left)
        x2s.append(right)
        centers.append((left + right) / 2)
        widths.append(right - left)
    # 两行由同一个合并框等分拆出（拆行识别时两行共用同一外框）→ 原排版按左对齐还原
    if max(x1s) - min(x1s) < 0.012 and max(x2s) - min(x2s) < 0.012:
        return "left"
    average_w = sum(widths) / len(widths)
    dx1 = max(x1s) - min(x1s)
    dx2 = max(x2s) - min(x2s)
    # 左/右对齐的两行：一侧边缘几乎重合，另一侧因行长不同明显错开；
    # 居中对齐的两行则是左右两侧错开量大致相等。
    if dx1 <= max(0.015, average_w * 0.12) and dx1 < dx2 * 0.5:
        return "left"
    if dx2 <= max(0.015, average_w * 0.12) and dx2 < dx1 * 0.5:
        return "right"
    if max(centers) - min(centers) <= max(0.015, average_w * 0.25):
        return "center"
    if dx1 <= max(0.018, average_w * 0.15):
        return "left"
    if dx2 <= max(0.018, average_w * 0.15):
        return "right"
    return "center"


def _place_avoid_caption(raw: str, source_rect, vertical: bool, base_size: int,
                         start: float, end: float,
                         source_regions: list[tuple[float, float, tuple[float, float, float, float]]],
                         placed: list[tuple[float, float, tuple[float, float, float, float]]],
                         width: int, height: int,
                         horizontal_align: str = "center",
                         line_boxes=None) -> tuple[list[tuple[str, str]], tuple[float, float, float, float]]:
    """围绕原文字框在上下左右附近找空位（不遮挡其它原文字框/已排字幕、不出屏幕）。

    找空位的优先顺序：横排先上下、再左右；竖排先左右、再上下（竖排放上下会让人
    在竖直方向找字，观感差）。返回 (事件列表[(覆盖标签, 正文)], 外接矩形)。
    竖排字幕保留原有多列排版
    （每列一个事件，阅读顺序从右到左），不再把多列压成一行。
    严格保持原地换行/分列；附近实在放不下时逐级缩小字号 -> 屏幕内兜底。
    """
    edge = max(6.0, min(width, height) * 0.009)
    gap_base = edge
    margin = 6.0

    def active(item_start: float, item_end: float) -> bool:
        return item_start < end and start < item_end

    def same_rect(a, b) -> bool:
        return all(abs(a[index] - b[index]) < 1.0 for index in range(4))

    blockers = [
        region_rect for region_start, region_end, region_rect in source_regions
        if active(region_start, region_end) and not same_rect(region_rect, source_rect)
    ]
    blockers += [rect for item_start, item_end, rect in placed if active(item_start, item_end)]

    def rect_inside(rect) -> bool:
        return (rect[0] >= edge - 0.5 and rect[1] >= edge - 0.5
                and rect[2] <= width - edge + 0.5 and rect[3] <= height - edge + 0.5)

    def overlap_area(rect, other) -> float:
        if not _rects_overlap(rect, other):
            return 0.0
        return (max(0.0, min(rect[2], other[2]) - max(rect[0], other[0]))
                * max(0.0, min(rect[3], other[3]) - max(rect[1], other[1])))

    def total_overlap(rect) -> float:
        return sum(overlap_area(rect, other) for other in blockers)

    def clamp_center_x(value: float, caption_w: float) -> float:
        half = caption_w / 2
        return max(edge + half, min(width - edge - half, value))

    def clamp_top(value: float, caption_h: float) -> float:
        return max(edge, min(height - edge - caption_h, value))

    # 横排字幕优先在原文上下找空位（保持原 X 位置，视线也自然落在原字幕附近）；
    # 上下都放不下时再依次试右侧、左侧。
    # 竖排字幕优先在原文左右找空位（竖排是自上而下的竖线，左右并排观看更自然，
    # 放到上下会让观众在竖直方向找字，体验差）；左右都放不下时再试下方、上方。
    if vertical:
        center_x = (source_rect[0] + source_rect[2]) / 2
        sides = ("left", "right") if center_x > width / 2 else ("right", "left")
        order = sides + ("below", "above")
    else:
        order = ("below", "above", "right", "left")

    def try_place(caption_w: float, caption_h: float, gap: float):
        if caption_w > width - 2 * edge or caption_h > height - 2 * edge:
            return None
        source_cx = (source_rect[0] + source_rect[2]) / 2
        source_cy = (source_rect[1] + source_rect[3]) / 2

        def anchor_cx() -> float:
            if horizontal_align == "left":
                left = max(edge, min(width - edge - caption_w, source_rect[0]))
                return left + caption_w / 2
            if horizontal_align == "right":
                left = max(edge, min(width - edge - caption_w, source_rect[2] - caption_w))
                return left + caption_w / 2
            return clamp_center_x(source_cx, caption_w)

        for side in order:
            if side == "below":
                cx = anchor_cx()
                top = source_rect[3] + gap
                for _ in range(24):
                    rect = (cx - caption_w / 2, top, cx + caption_w / 2, top + caption_h)
                    hits = [other for other in blockers if _rects_overlap(rect, other)]
                    if not hits:
                        break
                    pushed = max(other[3] for other in hits) + gap
                    if pushed <= top + 0.5:
                        break
                    top = pushed
                rect = (cx - caption_w / 2, top, cx + caption_w / 2, top + caption_h)
            elif side == "above":
                cx = anchor_cx()
                top = source_rect[1] - gap - caption_h
                for _ in range(24):
                    rect = (cx - caption_w / 2, top, cx + caption_w / 2, top + caption_h)
                    hits = [other for other in blockers if _rects_overlap(rect, other)]
                    if not hits:
                        break
                    pushed = min(other[1] for other in hits) - gap - caption_h
                    if pushed >= top - 0.5:
                        break
                    top = pushed
                rect = (cx - caption_w / 2, top, cx + caption_w / 2, top + caption_h)
            elif side == "right":
                left = source_rect[2] + gap
                top = clamp_top(source_cy - caption_h / 2, caption_h)
                for _ in range(24):
                    rect = (left, top, left + caption_w, top + caption_h)
                    hits = [other for other in blockers if _rects_overlap(rect, other)]
                    if not hits:
                        break
                    pushed = max(other[2] for other in hits) + gap
                    if pushed <= left + 0.5:
                        break
                    left = pushed
                cx = left + caption_w / 2
                rect = (left, top, left + caption_w, top + caption_h)
            else:  # left
                right = source_rect[0] - gap
                top = clamp_top(source_cy - caption_h / 2, caption_h)
                for _ in range(24):
                    rect = (right - caption_w, top, right, top + caption_h)
                    hits = [other for other in blockers if _rects_overlap(rect, other)]
                    if not hits:
                        break
                    pushed = min(other[0] for other in hits) - gap
                    if pushed >= right - 0.5:
                        break
                    right = pushed
                cx = right - caption_w / 2
                rect = (right - caption_w, top, right, top + caption_h)
            if rect_inside(rect) and total_overlap(rect) <= margin:
                return cx, top, rect
        return None

    def vertical_columns(font_size: int) -> tuple[list[str], float, float, list[float]]:
        """按阅读顺序（右列在前）返回原始竖排列；优先沿用原始逐列框的实际列间距。"""
        columns = _vertical_source_columns(
            raw, max(1.0, source_rect[2] - source_rect[0]),
            max(1.0, source_rect[3] - source_rect[1]))
        if not columns:
            columns = [re.sub(r"\s+", "", str(raw))]
        ink_w = font_size * 0.75
        source_cx = (source_rect[0] + source_rect[2]) / 2
        centers = _source_column_centers(line_boxes, len(columns), width)
        if centers:
            relative = [center - source_cx for center in centers]
            middle = (min(relative) + max(relative)) / 2
            offsets = [value - middle for value in relative]
            block_w = (max(relative) - min(relative)) + ink_w
        else:
            # 没有逐列框时按列间距=1×字号估算，仍保持右列在前、左右对称
            offsets = [((len(columns) - 1) / 2 - index) * font_size
                       for index in range(len(columns))]
            block_w = (len(columns) - 1) * font_size + ink_w
        block_h = max(len(column) for column in columns) * font_size * 1.02
        return columns, block_w, block_h, offsets

    def vertical_events(columns: list[str], font_size: int, cx: float, top: float,
                        offsets: list[float]) -> list[tuple[str, str]]:
        # columns 为阅读顺序：columns[0] 在最右侧，向左依次排列
        events: list[tuple[str, str]] = []
        for index, column in enumerate(columns):
            column_cx = cx + (offsets[index] if index < len(offsets) else 0.0)
            body = r"\N".join(_escape_ass_text(char) for char in column)
            events.append((f"{{\\an8\\pos({round(column_cx)},{round(top)})\\fs{font_size}}}", body))
        return events

    # 字号从目标字号开始逐级缩小；绝不自动换行/拆列，保持原字幕的换行与分列
    scales = (1.0, 0.9, 0.8, 0.72, 0.64, 0.56, 0.48, 0.4, 0.34, 0.28, 0.24, 0.2, 0.16, 0.12)
    min_font = max(8, min(int(base_size), 14))
    last_font = max(min_font, int(round(base_size * scales[-1])))
    last_w = 0.0
    last_h = 0.0
    for scale in scales:
        font_size = max(min_font, int(round(base_size * scale)))
        if vertical:
            columns, caption_w, caption_h, col_offsets = vertical_columns(font_size)
            result = try_place(caption_w, caption_h, max(gap_base, font_size * 0.3))
            if result is not None:
                cx, top, rect = result
                return vertical_events(columns, font_size, cx, top, col_offsets), rect
            last_font, last_w, last_h = font_size, caption_w, caption_h
            continue
        display = raw
        if not display.strip():
            continue
        lines = [line for line in display.splitlines() if line.strip()]
        estimate = _estimate_ass_rect(display, font_size, 0, 0)
        caption_w = estimate[2] - estimate[0]
        caption_h = estimate[3] - estimate[1]
        result = try_place(caption_w, caption_h, max(gap_base, font_size * 0.3))
        if result is not None:
            cx, top, rect = result
            if len(lines) > 1 and horizontal_align in ("left", "right"):
                # 双行/多行横字幕保持原排版的左对齐或右对齐（逐行独立事件），
                # 而不是用 \an8 把每一行都居中。
                step = font_size * 1.02
                aligned: list[tuple[str, str]] = []
                for index, line in enumerate(lines):
                    line_y = round(top + index * step)
                    if horizontal_align == "left":
                        overlay = f"{{\\an7\\pos({round(rect[0])},{line_y})\\fs{font_size}}}"
                    else:
                        overlay = f"{{\\an9\\pos({round(rect[2])},{line_y})\\fs{font_size}}}"
                    aligned.append((overlay, _escape_ass_text(line)))
                return aligned, rect
            overlay = f"{{\\an8\\pos({round(cx)},{round(top)})\\fs{font_size}}}"
            return [(overlay, _escape_ass_text(display))], rect
        last_font, last_w, last_h = font_size, caption_w, caption_h

    # 极拥挤兜底：最小字号放在原文字框附近并限制在屏幕内（允许少量重叠，但绝不超出画面）
    font_size = last_font
    source_cx = (source_rect[0] + source_rect[2]) / 2
    source_cy = (source_rect[1] + source_rect[3]) / 2
    if vertical:
        columns, caption_w, caption_h, col_offsets = vertical_columns(font_size)
        cx = clamp_center_x(source_cx, caption_w)
        top = clamp_top(source_cy - caption_h / 2, caption_h)
        rect = (cx - caption_w / 2, top, cx + caption_w / 2, top + caption_h)
        return vertical_events(columns, font_size, cx, top, col_offsets), rect
    if last_w <= 0 or last_h <= 0:
        estimate = _estimate_ass_rect(raw, font_size, 0, 0)
        last_w, last_h = estimate[2] - estimate[0], estimate[3] - estimate[1]
    if horizontal_align == "left":
        left = max(edge, min(width - edge - last_w, source_rect[0]))
        cx = left + last_w / 2
    elif horizontal_align == "right":
        left = max(edge, min(width - edge - last_w, source_rect[2] - last_w))
        cx = left + last_w / 2
    else:
        cx = clamp_center_x(source_cx, last_w)
    top = clamp_top(source_cy - last_h / 2, last_h)
    rect = (cx - last_w / 2, top, cx + last_w / 2, top + last_h)
    lines = [line for line in str(raw).splitlines() if line.strip()]
    if len(lines) > 1 and horizontal_align in ("left", "right"):
        step = font_size * 1.02
        aligned: list[tuple[str, str]] = []
        for index, line in enumerate(lines):
            line_y = round(top + index * step)
            if horizontal_align == "left":
                overlay = f"{{\\an7\\pos({round(rect[0])},{line_y})\\fs{font_size}}}"
            else:
                overlay = f"{{\\an9\\pos({round(rect[2])},{line_y})\\fs{font_size}}}"
            aligned.append((overlay, _escape_ass_text(line)))
        return aligned, rect
    overlay = f"{{\\an8\\pos({round(cx)},{round(top)})\\fs{font_size}}}"
    return [(overlay, _escape_ass_text(raw))], rect


def _cover_background_event(seg_start: float, seg_end: float, text_rect,
                            source_rect, width: int, height: int
                            ) -> tuple[int, float, float, str, str, str]:
    """覆盖原文字位置时在字幕下方垫一块半透明模糊暗底，遮住原字幕防止重影看不清。"""
    pad = max(12.0, min(width, height) * 0.016)
    x1 = max(0.0, min(text_rect[0], source_rect[0]) - pad)
    y1 = max(0.0, min(text_rect[1], source_rect[1]) - pad)
    x2 = min(float(width), max(text_rect[2], source_rect[2]) + pad)
    y2 = min(float(height), max(text_rect[3], source_rect[3]) + pad)
    box_w = max(1, round(x2 - x1))
    box_h = max(1, round(y2 - y1))
    blur = max(4, int(round(min(width, height) * 0.008)))
    overlay = (f"{{\\an7\\pos({round(x1)},{round(y1)})\\p1\\1c&H000000&\\1a&H48&"
               f"\\bord0\\shad0\\blur{blur}}}")
    body = f"m 0 0 l {box_w} 0 l {box_w} {box_h} l 0 {box_h}{{\\p0}}"
    return (0, seg_start, seg_end, "Default", overlay, body)


def _follow_vertical_events(raw: str, box, source_font: float, width: int, height: int,
                            edge: float, seg_start: float, seg_end: float,
                            placed: list, line_boxes=None
                            ) -> tuple[list[tuple[str, str]], tuple[float, float, float, float]]:
    """覆盖原文字位置（原“跟随”）的竖排字幕：按原字号竖排；严格保留原列数（右列在前），不自动分列。"""
    x1, y1, x2, y2 = (max(0.0, min(1.0, float(v))) for v in box)
    # raw 中每行是一列，顺序为阅读顺序（右列在前）；列数必须与原字幕一致
    compact_lines = _vertical_source_columns(raw, max(1.0, (x2 - x1) * width),
                                             max(1.0, (y2 - y1) * height))
    if not compact_lines:
        compact_lines = [re.sub(r"\s+", "", str(raw))]
    font = max(8.0, source_font)
    # 竖排单列至少要容纳一个字宽/高
    font = min(font, max(8.0, (height - 2 * edge) / 1.02), max(8.0, (width - 2 * edge) / 0.78))

    cx = (x1 + x2) / 2 * width
    cy = (y1 + y2) / 2 * height
    source_centers = _source_column_centers(line_boxes, len(compact_lines), width)

    def columns_for(current_font: float) -> tuple[list[str], float, float, list[float]]:
        # 保持原列数；优先沿用原始逐列框的实际列位置/列间距
        columns = list(compact_lines)
        ink_w = current_font * 0.75
        if source_centers:
            offsets = [center - cx for center in source_centers]
            block_w = (max(offsets) - min(offsets)) + ink_w
        else:
            offsets = [((len(columns) - 1) / 2 - index) * current_font
                       for index in range(len(columns))]
            block_w = (len(columns) - 1) * current_font + ink_w
        block_h = max(len(column) for column in columns) * current_font * 1.02
        return columns, block_w, block_h, offsets

    columns, block_w, block_h, col_offsets = columns_for(font)
    while (block_w > width - 2 * edge or block_h > height - 2 * edge) and font > 8.0:
        font *= 0.94
        columns, block_w, block_h, col_offsets = columns_for(font)

    new_cx, new_cy = _reposition_ass_rect(
        cx, cy, block_w, block_h, seg_start, seg_end, placed, width, height)
    left = new_cx - block_w / 2
    top = new_cy - block_h / 2
    font_size = max(8, int(round(font)))
    events: list[tuple[str, str]] = []
    if len(columns) == 1:
        body = r"\N".join(_escape_ass_text(char) for char in columns[0])
        events.append((f"{{\\an5\\pos({round(new_cx)},{round(new_cy)})\\fs{font_size}}}", body))
    else:
        # 多列竖排：columns[0] 放最右侧，向左依次排列，保持每列逐字竖排
        for index, column in enumerate(columns):
            column_cx = new_cx + (col_offsets[index] if index < len(col_offsets) else 0.0)
            body = r"\N".join(_escape_ass_text(char) for char in column)
            events.append((f"{{\\an8\\pos({round(column_cx)},{round(top)})\\fs{font_size}}}", body))
    rect = (left, top, left + block_w, top + block_h)
    return events, rect


def _follow_horizontal_event(raw: str, box, source_font: float, width: int, height: int,
                             edge: float, seg_start: float, seg_end: float,
                             placed: list, line_boxes=None,
                             horizontal_align: str = "center"
                             ) -> tuple[list[tuple[str, str]], tuple[float, float, float, float]]:
    """覆盖原文字位置（原“跟随”）的横排字幕：字号与原字幕一致；保留原始换行，不自动加行。"""
    x1, y1, x2, y2 = (max(0.0, min(1.0, float(v))) for v in box)
    cx = (x1 + x2) / 2 * width
    cy = (y1 + y2) / 2 * height
    max_width = width - 2 * edge
    min_font = max(8.0, min(width, height) * 0.008)
    font = max(min_font, source_font)
    font_size = max(8, int(round(font)))
    for _ in range(40):
        font_size = max(8, int(round(font)))
        estimate = _estimate_ass_rect(raw, font_size, cx, cy)
        fits_width = estimate[2] - estimate[0] <= max_width + 1.0
        fits_height = estimate[3] - estimate[1] <= height - 2 * edge + 1.0
        if fits_width and fits_height:
            break
        if font <= min_font:
            break
        font = max(min_font, font * 0.92)
    font_size = max(8, int(round(font)))
    lines = [line for line in str(raw).splitlines() if line.strip()]
    if len(lines) > 1 and horizontal_align in ("left", "right") and line_boxes \
            and len(line_boxes) == len(lines):
        # 原文字幕是左/右对齐的多行：逐行按原始框的锚点与行位置覆盖，避免被强制居中
        line_step = font_size * 1.02
        text_w = max(_ass_text_width(line, font_size) for line in lines)
        total_h = len(lines) * line_step
        rect_cx = (x1 + x2) / 2 * width
        rect_cy = (y1 + y2) / 2 * height
        new_cx, new_cy = _reposition_ass_rect(
            rect_cx, rect_cy, text_w, total_h, seg_start, seg_end, placed, width, height)
        shift_x = new_cx - rect_cx
        top = new_cy - total_h / 2
        events: list[tuple[str, str]] = []
        for index, line in enumerate(lines):
            box_item = line_boxes[index]
            line_y = round(top + index * line_step)
            if horizontal_align == "left":
                anchor = float(box_item[0]) * width + shift_x
                overlay = f"{{\\an7\\pos({round(anchor)},{line_y})\\fs{font_size}}}"
            else:
                anchor = float(box_item[2]) * width + shift_x
                overlay = f"{{\\an9\\pos({round(anchor)},{line_y})\\fs{font_size}}}"
            events.append((overlay, _escape_ass_text(line)))
        rect = (new_cx - text_w / 2, top, new_cx + text_w / 2, top + total_h)
        return events, rect
    display = raw
    body = _escape_ass_text(display)
    estimate = _estimate_ass_rect(display, font_size, cx, cy)
    new_cx, new_cy = _reposition_ass_rect(
        cx, cy, estimate[2] - estimate[0], estimate[3] - estimate[1],
        seg_start, seg_end, placed, width, height)
    rect = _estimate_ass_rect(display, font_size, new_cx, new_cy)
    overlay = f"{{\\an5\\pos({round(new_cx)},{round(new_cy)})\\fs{font_size}}}"
    return [(overlay, body)], rect


def _build_ass_events(segments: List[SubtitleSegment], width: int, height: int,
                      layout: str) -> list[tuple[int, float, float, str, str, str]]:
    """把字幕段排版为若干 (图层, 开始, 结束, 样式, 覆盖标签, 正文)，供 ASS / SSA 共用。

    layout=follow（界面“覆盖原文字位置”）时，文字上方用 Cover 样式（加粗描边），
    并在图层 0 额外垫一块半透明模糊暗底，盖住画面里原有字幕防止重影。
    """
    edge = max(4.0, min(width, height) * 0.012)
    base_size = max(12, int(round(min(width, height) * 0.042)))
    max_font = min(width, height) * 0.15
    placed: list[tuple[float, float, tuple[float, float, float, float]]] = []
    source_regions: list[tuple[float, float, tuple[float, float, float, float]]] = []
    for seg in segments:
        box = getattr(seg, "box", None)
        if box is not None and len(box) == 4:
            source_regions.append((seg.start, seg.end, _ass_box_rect(box, width, height)))
    events: list[tuple[int, float, float, str, str, str]] = []
    for seg in sorted(segments, key=lambda item: (item.start, item.end)):
        raw = str(seg.text)
        body = _escape_ass_text(raw)
        overlay = ""
        box = getattr(seg, "box", None)
        if box is not None and len(box) == 4 and layout != "bottom":
            line_boxes = getattr(seg, "line_boxes", None)
            vertical, source_font = _ass_font_from_box(
                raw, box, width, height, line_boxes=line_boxes)
            if not vertical:
                # 横排 AI 字体比原文字略大：统一缩小 8%（竖排保持原标定不变）
                source_font *= 0.92
            source_font = max(8.0, min(source_font, max_font))
            line_boxes = getattr(seg, "line_boxes", None)
            horizontal_align = "center" if vertical else _horizontal_alignment(raw, line_boxes)
            if layout == "avoid":
                source_rect = _ass_box_rect(box, width, height)
                # 与原字幕保持相同字号（不再用 base_size 砍小竖排字号）
                desired = max(8, int(round(source_font)))
                avoid_events, rect = _place_avoid_caption(
                    raw, source_rect, vertical, desired, seg.start, seg.end,
                    source_regions, placed, width, height,
                    horizontal_align=horizontal_align, line_boxes=line_boxes)
                placed.append((seg.start, seg.end, rect))
                for overlay, body in avoid_events:
                    events.append((0, seg.start, seg.end, "Default", overlay, body))
            elif vertical:
                column_events, rect = _follow_vertical_events(
                    raw, box, source_font, width, height, edge,
                    seg.start, seg.end, placed, line_boxes=line_boxes)
                placed.append((seg.start, seg.end, rect))
                source_rect = _ass_box_rect(box, width, height)
                events.append(_cover_background_event(
                    seg.start, seg.end, rect, source_rect, width, height))
                for column_overlay, column_body in column_events:
                    events.append((1, seg.start, seg.end, "Cover", column_overlay, column_body))
            else:
                follow_events, rect = _follow_horizontal_event(
                    raw, box, source_font, width, height, edge,
                    seg.start, seg.end, placed,
                    line_boxes=line_boxes, horizontal_align=horizontal_align)
                placed.append((seg.start, seg.end, rect))
                source_rect = _ass_box_rect(box, width, height)
                events.append(_cover_background_event(
                    seg.start, seg.end, rect, source_rect, width, height))
                for follow_overlay, follow_body in follow_events:
                    events.append((1, seg.start, seg.end, "Cover", follow_overlay, follow_body))
        else:
            events.append((0, seg.start, seg.end, "Default", overlay, body))
    return events


def generate_ass(segments: List[SubtitleSegment], output_path: str, layout: str = "avoid",
                 video_size: Optional[tuple[int, int]] = None) -> bool:
    """生成 ASS 字幕文件：白字黑描边，按视频真实分辨率与原文字框排版。

    layout:
      avoid（默认）：参考 LinguaGacha 的“避让原文字框”布局，在附近找空位，拥挤时换行/缩字号。
      follow：覆盖原文字位置（原“跟随”）：在原 OCR 位置与字号显示，文字下方自动垫
              半透明模糊暗底并加粗描边，避免与原字幕重叠看不清；重叠时自动避让。
      bottom：不定位，统一使用底部居中常规字幕样式。
    video_size: 视频真实宽高 (width, height)；缺省回退 1920×1080。
    """
    if video_size and len(video_size) == 2 and video_size[0] > 0 and video_size[1] > 0:
        width, height = int(video_size[0]), int(video_size[1])
    else:
        width, height = 1920, 1080
    base_size = max(12, int(round(min(width, height) * 0.042)))
    margin = max(8, int(round(min(width, height) * 0.04)))
    outline = max(1, int(round(min(width, height) * 0.0028)))
    cover_outline = max(3, int(round(min(width, height) * 0.0055)))
    layout = (layout or "avoid").strip().lower()
    if layout not in ("follow", "avoid", "bottom"):
        layout = "avoid"
    try:
        events = _build_ass_events(segments, width, height, layout)
        has_cover = any(style == "Cover" for _layer, _start, _end, style, _overlay, _body in events)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("[Script Info]\n")
            f.write("Title: Generated by AI 字幕工作台\n")
            f.write("ScriptType: v4.00+\n")
            f.write("WrapStyle: 0\n")
            f.write("ScaledBorderAndShadow: yes\n")
            f.write(f"PlayResX: {width}\n")
            f.write(f"PlayResY: {height}\n")
            f.write("Collisions: Normal\n\n")

            f.write("[V4+ Styles]\n")
            f.write("Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
                   "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
                   "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
                   "Alignment, MarginL, MarginR, MarginV, Encoding\n")
            f.write(f"Style: Default,Arial,{base_size},&H00FFFFFF,&H000000FF,&H00000000,&HFF000000,"
                    f"0,0,0,0,100,100,0,0,1,{outline},0,2,{margin},{margin},{margin},1\n")
            if has_cover:
                f.write(f"Style: Cover,Arial,{base_size},&H00FFFFFF,&H000000FF,&H00000000,&HFF000000,"
                        f"0,0,0,0,100,100,0,0,1,{cover_outline},0,2,{margin},{margin},{margin},1\n")
            f.write("\n[Events]\n")
            f.write("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
            for layer, seg_start, seg_end, style, overlay, body in events:
                start = format_timestamp(seg_start, "ass")
                end = format_timestamp(seg_end, "ass")
                f.write(f"Dialogue: {layer},{start},{end},{style},,0,0,0,,{overlay}{body}\n")
        return True
    except Exception as e:
        print(f"生成 ASS 文件失败: {e}")
        return False


def generate_sub(segments: List[SubtitleSegment], output_path: str, fps: float = 25.0) -> bool:
    """生成 MicroDVD 格式字幕文件"""
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            for seg in segments:
                start_frame = int(seg.start * fps)
                end_frame = int(seg.end * fps)
                text = seg.text.replace('\n', '|')
                f.write(f"{{{start_frame}}}{{{end_frame}}}{text}\n")
        return True
    except Exception as e:
        print(f"生成 SUB 文件失败: {e}")
        return False


def generate_ssa(segments: List[SubtitleSegment], output_path: str,
                 video_size: Optional[tuple[int, int]] = None,
                 layout: str = "avoid") -> bool:
    """生成 SSA v4 字幕文件（支持真实分辨率、字幕格式标签与位置/字号）。"""
    if video_size and len(video_size) == 2 and video_size[0] > 0 and video_size[1] > 0:
        width, height = int(video_size[0]), int(video_size[1])
    else:
        width, height = 1920, 1080
    base_size = max(12, int(round(min(width, height) * 0.042)))
    margin = max(8, int(round(min(width, height) * 0.04)))
    outline = max(1, int(round(min(width, height) * 0.0028)))
    cover_outline = max(3, int(round(min(width, height) * 0.0055)))
    layout = (layout or "avoid").strip().lower()
    if layout not in ("follow", "avoid", "bottom"):
        layout = "avoid"
    try:
        events = _build_ass_events(segments, width, height, layout)
        has_cover = any(style == "Cover" for _layer, _start, _end, style, _overlay, _body in events)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("[Script Info]\n")
            f.write("Title: Generated by AI 字幕工作台\n")
            f.write("ScriptType: v4.00\n")
            f.write("Collisions: Normal\n")
            f.write("PlayDepth: 0\n")
            f.write(f"PlayResX: {width}\n")
            f.write(f"PlayResY: {height}\n\n")

            f.write("[V4 Styles]\n")
            f.write("Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
                   "TertiaryColour, BackColour, Bold, Italic, BorderStyle, Outline, "
                   "Shadow, Alignment, MarginL, MarginR, MarginV, AlphaLevel, Encoding\n")
            f.write(f"Style: Default,Arial,{base_size},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,"
                    f"0,0,1,{outline},0,2,{margin},{margin},{margin},0,1\n")
            if has_cover:
                f.write(f"Style: Cover,Arial,{base_size},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,"
                        f"0,0,1,{cover_outline},0,2,{margin},{margin},{margin},0,1\n")
            f.write("\n[Events]\n")
            f.write("Format: Marked, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
            for layer, seg_start, seg_end, style, overlay, body in events:
                start = format_timestamp(seg_start, "ass")
                end = format_timestamp(seg_end, "ass")
                f.write(f"Dialogue: Marked={layer},{start},{end},{style},,0,0,0,,{overlay}{body}\n")
        return True
    except Exception as e:
        print(f"生成 SSA 文件失败: {e}")
        return False


def generate_idx(segments: List[SubtitleSegment], output_path: str, fps: float = 25.0) -> bool:
    """生成 .idx 字幕索引，并在同目录写出同名 .sub（MicroDVD 文本）。

    .idx 本身只是索引，画面字幕数据在同名 .sub 里，两个文件需要放在一起使用。
    """
    try:
        index_path = Path(output_path)
        sub_path = index_path.with_suffix(".sub")
        if not generate_sub(segments, str(sub_path), fps):
            return False
        with open(index_path, 'w', encoding='utf-8') as f:
            f.write("# 字幕索引（配合同名 .sub 使用）\n")
            f.write("[MetaData]\n")
            f.write("Format=MicroDVD\n")
            f.write(f"FPS={fps:.3f}\n")
            f.write(f"File={sub_path.name}\n")
            f.write(f"Cues={len(segments)}\n\n")
            f.write("[Index]\n")
            for number, seg in enumerate(segments, 1):
                start = format_timestamp(seg.start, "srt")
                end = format_timestamp(seg.end, "srt")
                f.write(f"#{number:04d} {start} --> {end}\n")
        return True
    except Exception as e:
        print(f"生成 IDX 文件失败: {e}")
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


def generate_output(segments: List[SubtitleSegment], output_path: str, format: str = "ass",
                    fps: float = 25.0, layout: str = "avoid",
                    video_size: Optional[tuple[int, int]] = None) -> bool:
    """根据格式生成字幕文件
    
    Args:
        segments: 字幕片段列表
        output_path: 输出文件路径
        format: 输出格式 (srt, vtt, ass, ssa, sub, idx, txt, json)
        fps: SUB/IDX 格式的帧率
        layout: ASS 字幕布局（follow/avoid/bottom）
        video_size: 视频真实宽高，用于 ASS/SSA 的 PlayRes 与字号换算
    
    Returns:
        成功返回 True
    """
    format = format.lower()
    
    generators = {
        "srt": generate_srt,
        "vtt": generate_vtt,
        "ass": lambda s, p: generate_ass(s, p, layout, video_size=video_size),
        "ssa": lambda s, p: generate_ssa(s, p, video_size=video_size, layout=layout),
        "sub": lambda s, p: generate_sub(s, p, fps),
        "idx": lambda s, p: generate_idx(s, p, fps),
        "txt": generate_txt,
        "json": generate_json,
    }
    
    generator = generators.get(format, generate_srt)
    success = generator(segments, output_path)
    
    if success:
        print(f"   ✅ 已保存: {output_path}")
    
    return success


# ==================== 批量处理函数 ====================

def get_video_files(directory: str, extensions: List[str] = None) -> List[Path]:
    """递归获取目录下所有视频文件
    
    Args:
        directory: 目录路径
        extensions: 视频文件扩展名列表
    
    Returns:
        视频文件路径列表
    """
    if extensions is None:
        extensions = [
            ".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".wmv", ".m4v",
            ".mpg", ".mpeg", ".3gp", ".ts", ".mts", ".m2ts", ".wmv", ".ogv"
        ]
    
    video_files = []
    directory_path = Path(directory)
    
    for ext in extensions:
        video_files.extend(directory_path.rglob(f"*{ext}"))
        video_files.extend(directory_path.rglob(f"*{ext.upper()}"))
    
    # 去重并排序
    return sorted(set(video_files))


def process_single_video(
    video_path: Path,
    language: Optional[str],
    model_size: str = "medium",
    device: str = "auto",
    output_format: str = "srt",
    verbose: bool = True,
    subtitle_log: Optional[SubtitleLog] = None
) -> bool:
    """处理单个视频文件
    
    Args:
        video_path: 视频文件路径
        language: 语言代码（None 表示自动检测）
        model_size: 模型大小
        device: 设备类型
        output_format: 输出格式
        verbose: 是否打印详细信息
        subtitle_log: 日志对象
    
    Returns:
        成功返回 True
    """
    # 检查视频文件是否存在
    if not video_path.exists():
        error_msg = f"视频文件不存在: {video_path}"
        if verbose:
            print(f"\n{'='*60}")
            print(f"跳过: {video_path.name}")
            print(f"{'='*60}")
            print(f"   ❌ {error_msg}")
        if subtitle_log:
            subtitle_log.set_status(str(video_path), 'failed', error_msg)
        return False
    
    # 检查是否已存在字幕文件（任意格式）
    output_path = video_path.with_suffix(f".{output_format}")
    if has_external_subtitle(video_path):
        if verbose:
            print(f"\n{'='*60}")
            print(f"跳过: {video_path.name}")
            print(f"{'='*60}")
            print(f"   ⏭️ 已存在字幕文件")
        # 记录成功日志（即使是跳过，也算成功状态）
        if subtitle_log:
            subtitle_log.set_status(str(video_path), 'success')
        return True
    
    # 检查日志中是否之前处理失败
    if subtitle_log and subtitle_log.is_failed(str(video_path)):
        if verbose:
            print(f"\n{'='*60}")
            print(f"跳过: {video_path.name}")
            print(f"{'='*60}")
            print(f"   ⏭️ 之前处理失败，已跳过")
        return True
    
    # 检查日志中是否之前处理成功
    if subtitle_log and subtitle_log.is_success(str(video_path)):
        if verbose:
            print(f"\n{'='*60}")
            print(f"跳过: {video_path.name}")
            print(f"{'='*60}")
            print(f"   ⏭️ 之前已处理成功，已跳过")
        return True
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"处理: {video_path.name}")
        print(f"{'='*60}")
    
    process_start_time = time.time()
    
    # 检查 FFmpeg
    if not check_ffmpeg():
        error_msg = "FFmpeg 未安装"
        if verbose:
            print(f"错误：{error_msg}")
            # print(f"⏱️ 总耗时: {time.time() - process_start_time:.1f}秒")
        if subtitle_log:
            subtitle_log.set_status(str(video_path), 'failed', error_msg)
        return False
    
    # 创建临时目录
    with tempfile.TemporaryDirectory() as temp_dir:
        audio_path = os.path.join(temp_dir, "audio.wav")
        
        # 提取音频
        if not extract_audio(str(video_path), audio_path):
            error_msg = "提取音频失败"
            if verbose:
                print(f"错误：{error_msg}")
                print(f"⏱️ 总耗时: {time.time() - process_start_time:.1f}秒")
            if subtitle_log:
                subtitle_log.set_status(str(video_path), 'failed', error_msg)
            return False
        
        # 转录
        try:
            segments, audio_duration, transcription_time = transcribe_audio(
                audio_path,
                model_size=model_size,
                device=device,
                language=language,
                task="transcribe",
                verbose=verbose
            )
        except Exception as e:
            error_msg = f"转录失败: {str(e)}"
            if verbose:
                print(f"错误：{error_msg}")
                print(f"⏱️ 总耗时: {time.time() - process_start_time:.1f}秒")
            if subtitle_log:
                subtitle_log.set_status(str(video_path), 'failed', error_msg)
            return False
        
        if not segments:
            error_msg = "❌未检测到语音"
            if verbose:
                print(f"   {error_msg}")
                print(f"⏱️ 总耗时: {time.time() - process_start_time:.1f}秒")
            if subtitle_log:
                subtitle_log.set_status(str(video_path), 'failed', error_msg)
            return False
        
        # 正则清洗 + 逐行/逐句投票：过滤 mmm / ii / 啊啊啊 之类无意义内容
        segments, filter_stats, filter_verdict = clean_segments(segments, "asr", load_filter_config())
        if verbose and filter_stats["removed"]:
            print(f"   筛选：删除 {filter_stats['removed']} 行，改写 {filter_stats['rewritten']} 行")
        if not segments or not filter_verdict["valid"]:
            error_msg = f"字幕内容无效（{filter_verdict['reason'] or '全部被筛除'}），已跳过"
            if verbose:
                print(f"   {error_msg}")
                print(f"⏱️ 总耗时: {time.time() - process_start_time:.1f}秒")
            if subtitle_log:
                subtitle_log.set_status(str(video_path), 'failed', error_msg)
            return False

        # 生成字幕文件（output_path 在函数开头已定义）
        subtitle_fps = detect_fps(str(video_path)) if output_format in ("sub", "idx") else 25.0
        video_size = detect_video_size(str(video_path)) if output_format in ("ass", "ssa") else None
        if generate_output(segments, str(output_path), format=output_format, fps=subtitle_fps,
                           video_size=video_size):
            if verbose:
                print(f"   字幕文件: {output_path}")
                print(f"⏱️ 总耗时: {time.time() - process_start_time:.1f}秒")
            if subtitle_log:
                subtitle_log.set_status(str(video_path), 'success')
            return True
        else:
            error_msg = "生成字幕文件失败"
            if verbose:
                print(f"错误：{error_msg}")
                print(f"⏱️ 总耗时: {time.time() - process_start_time:.1f}秒")
            if subtitle_log:
                subtitle_log.set_status(str(video_path), 'failed', error_msg)
            return False


def generate_subtitles_batch(
    directory: str,
    language: Optional[str],
    model_size: str = "medium",
    device: str = "auto",
    output_format: str = "srt",
    verbose: bool = True
) -> Tuple[int, int]:
    """批量处理目录下的所有视频文件
    
    Args:
        directory: 目录路径
        language: 语言代码（None 表示自动检测）
        model_size: 模型大小
        device: 设备类型
        output_format: 输出格式
        verbose: 是否打印详细信息
    
    Returns:
        (成功数量, 失败数量)
    """
    print(f"\n{'#'*60}")
    print(f"批量生成字幕")
    print(f"{'#'*60}")
    print(f"目录: {directory}")
    print(f"语言: {LANGUAGE_NAMES.get(language, '自动检测') if language else '自动检测'}")
    print(f"模型: {model_size}")
    print(f"格式: {output_format}")
    print(f"{'#'*60}")
    
    # 初始化日志系统
    subtitle_log = SubtitleLog(directory)
    print(f"日志文件: {subtitle_log.log_path}")
    print(f"之前成功: {subtitle_log.get_success_count()} 个")
    print(f"之前失败: {subtitle_log.get_failed_count()} 个")
    print(f"{'#'*60}")
    
    # 获取视频文件
    video_files = get_video_files(directory)
    
    if not video_files:
        print("未找到任何视频文件")
        return 0, 0
    
    print(f"\n找到 {len(video_files)} 个视频文件\n")
    
    success_count = 0
    fail_count = 0
    skipped_count = 0
    
    for i, video_path in enumerate(video_files, 1):
        print(f"\n[{i}/{len(video_files)}]", end=" ")
        
        try:
            success = process_single_video(
                video_path,
                language=language,
                model_size=model_size,
                device=device,
                output_format=output_format,
                verbose=verbose,
                subtitle_log=subtitle_log
            )
            
            if success:
                success_count += 1
            else:
                fail_count += 1
                
        except Exception as e:
            print(f"错误：处理 {video_path.name} 时发生异常: {e}")
            fail_count += 1
    
    # 打印统计
    print(f"\n{'='*60}")
    print(f"批量处理完成")
    print(f"{'='*60}")
    print(f"成功: {success_count}")
    print(f"失败: {fail_count}")
    print(f"总计处理: {success_count + fail_count}")
    print(f"日志记录: {subtitle_log.get_success_count()} 成功, {subtitle_log.get_failed_count()} 失败")
    print(f"{'='*60}")
    
    return success_count, fail_count


# ==================== 交互界面函数 ====================

QUICK_LANGUAGES = [
    ("auto", "自动检测"),
    ("zh", "中文"),
    ("en", "英文"),
    ("ja", "日语"),
    ("other", "其它语言..."),
]


def select_language_interactive() -> str:
    """交互式选择语言
    
    Returns:
        语言代码字符串
    """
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
    """从完整语言列表中选择语言
    
    Returns:
        语言代码字符串
    """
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


def select_model_size() -> str:
    """选择模型大小"""
    print("\n" + "=" * 50)
    print("选择 Whisper 模型大小")
    print("=" * 50)
    print("  1. tiny    (~1GB)   - 最快，质量最低")
    print("  2. base    (~1GB)   - 快，质量较低")
    print("  3. small   (~2GB)   - 中等速度，质量中等")
    print("  4. medium  (~5GB)   - 较慢，质量较好")
    print("  5. large-v3 (~13GB) - 最慢，质量最好")
    print("=" * 50)
    
    model_map = {
        "1": "tiny",
        "2": "base",
        "3": "small",
        "4": "medium",
        "5": "large-v3"
    }
    
    while True:
        choice = input("\n请输入选项编号 (1-5，默认5): ").strip() or "5"
        if choice in model_map:
            return model_map[choice]
        print("无效选项，请重新输入")


def select_output_format() -> str:
    """选择输出格式（语音、画面识别共用）"""
    print("\n" + "=" * 50)
    print("选择字幕输出格式")
    print("=" * 50)
    print("  1. ass  - ASS 高级字幕格式（默认，支持位置/字号）")
    print("  2. srt  - 兼容性最好")
    print("  3. vtt  - WebVTT 格式")
    print("  4. ssa  - SSA 高级字幕格式")
    print("  5. sub  - MicroDVD 文本字幕（按视频帧率换算）")
    print("  6. idx  - 索引文件，同时生成同名 .sub")
    print("  7. txt  - 纯文本（无时间戳）")
    print("  8. json - JSON 格式")
    print("=" * 50)
    
    format_map = {
        "1": "ass",
        "2": "srt",
        "3": "vtt",
        "4": "ssa",
        "5": "sub",
        "6": "idx",
        "7": "txt",
        "8": "json",
    }
    
    while True:
        choice = input("\n请输入选项编号 (1-8，默认1): ").strip() or "1"
        if choice in format_map:
            return format_map[choice]
        print("无效选项，请重新输入")


def generate_subtitles_handler(directory: str, enable_pushplus: bool = False):
    """字幕生成工具的处理函数"""
    print("\n" + "=" * 60)
    print("字幕生成工具")
    print("=" * 60)
    print(f"目录: {directory}")
    print("=" * 60)
    
    language = select_language_interactive()
    if language == "auto":
        language = None
    
    lang_display = LANGUAGE_NAMES.get(language, "自动检测") if language else "自动检测"
    print(f"\n已选择语言: {lang_display}")
    
    model_size = select_model_size()
    print(f"已选择模型: {model_size}")
    
    output_format = select_output_format()
    print(f"已选择格式: {output_format}")
    
    print("\n" + "=" * 60)
    confirm = input("是否开始处理？(Y/N，默认Y): ").strip().lower() or "y"
    if confirm not in ('y', 'yes'):
        print("已取消操作")
        return
    
    generate_subtitles_batch(
        directory=directory,
        language=language,
        model_size=model_size,
        device="auto",
        output_format=output_format,
        verbose=True
    )


# ==================== 主函数 ====================

def main(
    directory: str,
    language: Optional[str],
    model_size: str = "medium",
    device: str = "auto",
    output_format: str = "srt"
):
    """批量生成字幕的主函数
    
    Args:
        directory: 要处理的目录路径
        language: 语言代码（None 表示自动检测）
        model_size: 模型大小
        device: 设备类型
        output_format: 输出格式
    """
    generate_subtitles_batch(
        directory=directory,
        language=language,
        model_size=model_size,
        device=device,
        output_format=output_format,
        verbose=True
    )


def has_external_subtitle(video_path: Path) -> bool:
    """检查视频是否有外挂字幕文件
    
    Args:
        video_path: 视频文件路径
        
    Returns:
        是否存在匹配的外挂字幕文件
    """
    subtitle_extensions = [".srt", ".ass", ".ssa", ".vtt", ".sub", ".smi", ".json", ".txt"]
    
    video_stem = video_path.stem
    video_dir = video_path.parent
    
    for ext in subtitle_extensions:
        subtitle_path = video_dir / (video_stem + ext)
        if subtitle_path.exists():
            return True
    
    return False


def scan_and_organize_no_subtitle_videos(directory: str, enable_pushplus: bool = False):
    """扫描目录下视频是否有字幕（内嵌或外挂），无字幕视频移到"无字幕"文件夹
    
    Args:
        directory: 要扫描的目录路径
        enable_pushplus: 是否启用推送通知（预留）
    """
    print("\n" + "=" * 60)
    print("扫描无字幕视频并归类")
    print("=" * 60)
    print(f"目录: {directory}")
    print("=" * 60)
    
    video_extensions = [
        ".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".wmv", ".m4v",
        ".mpg", ".mpeg", ".3gp", ".ts", ".mts", ".m2ts", ".ogv"
    ]
    
    no_subtitle_folder = Path(directory) / "无字幕"
    
    video_files = []
    directory_path = Path(directory)
    
    for ext in video_extensions:
        video_files.extend(directory_path.glob(f"*{ext}"))
        video_files.extend(directory_path.glob(f"*{ext.upper()}"))
    
    video_files = sorted(set(video_files))
    
    if not video_files:
        print("未找到任何视频文件")
        return
    
    print(f"\n找到 {len(video_files)} 个视频文件")
    
    videos_with_subtitle = []
    videos_without_subtitle = []
    
    print("\n" + "-" * 60)
    print("扫描结果:")
    print("-" * 60)
    
    subtitle_keywords = ["字幕", "chs", "简体", "繁体", "中文", ".sub"]
    
    for video_path in video_files:
        has_embedded = check_existing_subtitles(str(video_path))
        has_external = has_external_subtitle(video_path)
        
        file_name_lower = video_path.name.lower()
        has_subtitle_in_name = any(kw.lower() in file_name_lower for kw in subtitle_keywords)
        
        if has_embedded:
            print(f"  ✅ {video_path.name} - 内嵌字幕")
            videos_with_subtitle.append((video_path, "内嵌字幕"))
        elif has_external:
            print(f"  ✅ {video_path.name} - 外挂字幕")
            videos_with_subtitle.append((video_path, "外挂字幕"))
        elif has_subtitle_in_name:
            print(f"  ✅ {video_path.name} - 文件名含字幕关键词")
            videos_with_subtitle.append((video_path, "文件名含字幕关键词"))
        else:
            print(f"  ❌ {video_path.name} - 无字幕")
            videos_without_subtitle.append(video_path)
    
    print("-" * 60)
    print(f"\n有字幕: {len(videos_with_subtitle)} 个")
    print(f"无字幕: {len(videos_without_subtitle)} 个")
    
    if videos_without_subtitle:
        print(f"\n将移动 {len(videos_without_subtitle)} 个无字幕视频到: {no_subtitle_folder}")
        
        if not no_subtitle_folder.exists():
            no_subtitle_folder.mkdir(parents=True)
            print(f"已创建文件夹: {no_subtitle_folder}")
        
        moved_count = 0
        for video_path in videos_without_subtitle:
            try:
                dest_path = no_subtitle_folder / video_path.name
                video_path.rename(dest_path)
                print(f"  ✓ 已移动: {video_path.name}")
                moved_count += 1
            except Exception as e:
                print(f"  ✗ 移动失败: {video_path.name} - {e}")
        
        print(f"\n成功移动 {moved_count} 个文件")
    else:
        print("\n所有视频都有字幕，无需移动")


def adjust_subtitle_timing(directory: str, enable_pushplus: bool = False):
    """调整字幕时间 - 提前开始/结束显示
    
    Args:
        directory: 要扫描的目录路径
        enable_pushplus: 是否启用推送通知（预留）
    """
    print("\n" + "=" * 60)
    print("调整字幕时间")
    print("=" * 60)
    print(f"目录: {directory}")
    print("=" * 60)
    
    subtitle_extensions = [".srt", ".ass", ".ssa", ".vtt", ".sub"]
    subtitle_files = []
    directory_path = Path(directory)
    
    for ext in subtitle_extensions:
        subtitle_files.extend(directory_path.glob(f"*{ext}"))
        subtitle_files.extend(directory_path.glob(f"*{ext.upper()}"))
    
    subtitle_files = sorted(set(subtitle_files))
    
    if not subtitle_files:
        print("未找到任何字幕文件")
        return
    
    print(f"\n找到 {len(subtitle_files)} 个字幕文件:")
    for idx, sf in enumerate(subtitle_files, 1):
        print(f"  {idx}. {sf.name}")
    
    while True:
        try:
            choice = int(input(f"\n请选择要编辑的字幕文件 (1-{len(subtitle_files)}): "))
            if 1 <= choice <= len(subtitle_files):
                selected_file = subtitle_files[choice - 1]
                break
            print(f"请输入 1-{len(subtitle_files)} 之间的数字")
        except ValueError:
            print("请输入有效的数字")
    
    print(f"\n选择的文件: {selected_file.name}")
    
    while True:
        try:
            advance_start = float(input("字幕提前多少秒开始显示 (正数为提前): "))
            break
        except ValueError:
            print("请输入有效的数字")
    
    while True:
        try:
            advance_end = float(input("字幕提前多少秒结束显示 (正数为提前): "))
            break
        except ValueError:
            print("请输入有效的数字")
    
    print(f"\n正在调整: 提前 {advance_start} 秒开始，提前 {advance_end} 秒结束")
    
    advance_start_ms = int(advance_start * 1000)
    advance_end_ms = int(advance_end * 1000)
    
    try:
        import pysubs2
        subs = pysubs2.load(str(selected_file))
        
        for line in subs:
            new_start = max(0, line.start - advance_start_ms)
            new_end = max(new_start, line.end - advance_end_ms)
            line.start = new_start
            line.end = new_end
        
        subs.save(str(selected_file))
        print(f"\n✓ 已成功调整字幕时间: {selected_file.name}")
        
    except Exception as e:
        print(f"\n✗ 调整失败: {e}")


def get_subtitle_streams(video_path: str) -> List[Dict]:
    """获取视频中的所有字幕流信息
    
    Args:
        video_path: 视频文件路径
        
    Returns:
        字幕流列表，每个元素包含 index, codec_name, language, title
    """
    streams = []
    
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", "-select_streams", "s", video_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding='utf-8',
            errors='ignore'
        )
        
        if result.returncode != 0:
            return streams
        
        info = json.loads(result.stdout)
        
        for idx, stream in enumerate(info.get('streams', [])):
            codec_name = stream.get('codec_name', 'unknown')
            language = stream.get('tags', {}).get('language', 'und')
            title = stream.get('tags', {}).get('title', '')
            
            streams.append({
                'index': idx,
                'codec_name': codec_name,
                'language': language,
                'title': title
            })
    
    except Exception as e:
        print(f"检测字幕流失败: {e}")
    
    return streams


def codec_to_extension(codec_name: str) -> str:
    """根据编解码器名称确定输出文件扩展名"""
    codec_map = {
        'subrip': '.srt',
        'ass': '.ass',
        'ssa': '.ssa',
        'mov_text': '.srt',
        'hdmv_pgs_subtitle': '.sup',
        'dvd_subtitle': '.sub',
        'dvb_subtitle': '.sub',
        'webvtt': '.vtt',
    }
    return codec_map.get(codec_name, '.srt')


def _find_videos_in_directory(directory: str) -> List[Path]:
    """查找目录下（不含子目录）的所有视频文件"""
    video_extensions = [
        ".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".wmv", ".m4v",
        ".mpg", ".mpeg", ".3gp", ".ts", ".mts", ".m2ts", ".ogv"
    ]
    directory_path = Path(directory)
    video_files = []
    for ext in video_extensions:
        video_files.extend(directory_path.glob(f"*{ext}"))
        video_files.extend(directory_path.glob(f"*{ext.upper()}"))
    return sorted(set(video_files))


def _select_subtitle_mode() -> str:
    """选择处理模式：1=指定视频，2=批量处理当前目录所有视频"""
    print("\n请选择处理模式:")
    print("  1. 指定某个视频进行处理")
    print("  2. 批量处理当前目录下的所有视频")
    mode = input("请选择 (1/2，默认 1): ").strip()
    return "2" if mode == "2" else "1"


def _extract_subtitles_from_single_video(video_path: Path, interactive: bool) -> int:
    """提取单个视频的内嵌字幕，返回成功提取的字幕文件数量

    Args:
        video_path: 视频文件路径
        interactive: True 时为指定视频模式（可选择字幕流），False 时提取全部字幕流
    """
    subtitle_streams = get_subtitle_streams(str(video_path))
    
    if not subtitle_streams:
        print("未检测到内嵌字幕流")
        return 0
    
    print(f"\n检测到 {len(subtitle_streams)} 个字幕流:")
    for i, stream in enumerate(subtitle_streams, 1):
        lang_name = LANGUAGE_NAMES.get(stream['language'], stream['language'])
        title_info = f" - {stream['title']}" if stream['title'] else ""
        print(f"  {i}. 编号: {stream['index']}, 编码: {stream['codec_name']}, 语言: {lang_name}{title_info}")
    
    if interactive:
        while True:
            choice = input(f"\n请选择要提取的字幕流 (1-{len(subtitle_streams)})，或输入 'all' 提取全部: ").strip().lower()
            if choice == 'all':
                selected_indices = [s['index'] for s in subtitle_streams]
                break
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(subtitle_streams):
                    selected_indices = [subtitle_streams[idx]['index']]
                    break
                print(f"请输入 1-{len(subtitle_streams)} 之间的数字或 'all'")
            except ValueError:
                print(f"请输入 1-{len(subtitle_streams)} 之间的数字或 'all'")
    else:
        selected_indices = [s['index'] for s in subtitle_streams]
    
    video_stem = video_path.stem
    video_dir = video_path.parent
    
    extracted_count = 0
    
    for stream_index in selected_indices:
        stream = subtitle_streams[stream_index]
        ext = codec_to_extension(stream['codec_name'])
        
        if len(subtitle_streams) > 1:
            lang_suffix = f".{stream['language']}" if stream['language'] != 'und' else f".{stream_index}"
            output_path = video_dir / f"{video_stem}{lang_suffix}{ext}"
        else:
            output_path = video_dir / f"{video_stem}{ext}"
        
        print(f"\n正在提取字幕流 {stream_index} 到: {output_path.name}")
        
        try:
            result = subprocess.run(
                ["ffmpeg", "-y", "-i", str(video_path), "-map", f"0:s:{stream_index}", "-c:s", "copy", str(output_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding='utf-8',
                errors='ignore'
            )
            
            if result.returncode == 0:
                print(f"  ✓ 提取成功")
                extracted_count += 1
            else:
                print(f"  ✗ 提取失败: {result.stderr[:200]}")
        
        except Exception as e:
            print(f"  ✗ 提取失败: {e}")
    
    return extracted_count


def extract_subtitle_from_video(directory: str, enable_pushplus: bool = False):
    """从视频中分离内嵌字幕文件（指定单个视频 / 批量处理当前目录）
    
    Args:
        directory: 目录路径（用于批量处理）
        enable_pushplus: 是否启用推送通知（预留）
    """
    print("\n" + "=" * 60)
    print("从视频中分离内嵌字幕")
    print("=" * 60)
    
    mode = _select_subtitle_mode()
    
    if mode == "2":
        video_files = _find_videos_in_directory(directory)
        
        if not video_files:
            print(f"当前目录中未找到视频文件: {directory}")
            return
        
        print(f"\n找到 {len(video_files)} 个视频文件，开始批量提取...")
        
        total_extracted = 0
        for i, video_path in enumerate(video_files, 1):
            print(f"\n[{i}/{len(video_files)}] 正在处理: {video_path.name}")
            total_extracted += _extract_subtitles_from_single_video(video_path, interactive=False)
        
        print(f"\n批量处理完成，共提取 {total_extracted} 个字幕文件")
        return
    
    video_path = input("请输入视频文件路径: ").strip()
    
    if not video_path:
        print("未输入视频路径")
        return
    
    video_path = Path(video_path)
    
    if not video_path.exists():
        print(f"文件不存在: {video_path}")
        return
    
    print(f"\n正在分析视频: {video_path.name}")
    extracted_count = _extract_subtitles_from_single_video(video_path, interactive=True)
    print(f"\n共提取 {extracted_count} 个字幕文件")


def _remove_subtitles_from_single_video(video_path: Path, interactive: bool) -> bool:
    """删除单个视频的内嵌字幕流，返回是否成功

    Args:
        video_path: 视频文件路径
        interactive: True 时逐个确认，False 时直接删除（批量模式）
    """
    print(f"\n正在分析视频: {video_path.name}")
    
    subtitle_streams = get_subtitle_streams(str(video_path))
    
    if not subtitle_streams:
        print("未检测到内嵌字幕流")
        return False
    
    print(f"\n检测到 {len(subtitle_streams)} 个字幕流:")
    for i, stream in enumerate(subtitle_streams, 1):
        lang_name = LANGUAGE_NAMES.get(stream['language'], stream['language'])
        title_info = f" - {stream['title']}" if stream['title'] else ""
        print(f"  {i}. 编号: {stream['index']}, 编码: {stream['codec_name']}, 语言: {lang_name}{title_info}")
    
    if interactive:
        confirm = input("\n确定要删除以上所有字幕流吗？(Y/N，默认N): ").strip().lower()
        if confirm not in ('y', 'yes'):
            print("已取消操作")
            return False
    
    temp_path = video_path.parent / f"{video_path.stem}_temp{video_path.suffix}"
    
    print(f"\n正在处理...")
    
    try:
        result = subprocess.run(
            ["ffmpeg", "-i", str(video_path), "-map", "0", "-map", "-0:s", "-c", "copy", str(temp_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding='utf-8',
            errors='ignore'
        )
        
        if result.returncode == 0:
            video_path.unlink()
            temp_path.rename(video_path)
            print(f"  ✓ 删除成功")
            
            remaining_streams = get_subtitle_streams(str(video_path))
            if remaining_streams:
                print(f"  ⚠️ 仍检测到 {len(remaining_streams)} 个字幕流")
            else:
                print(f"  ✓ 已确认所有字幕流已移除")
            return True
        else:
            if temp_path.exists():
                temp_path.unlink()
            print(f"  ✗ 删除失败: {result.stderr[:200]}")
            return False
    
    except Exception as e:
        if temp_path.exists():
            temp_path.unlink()
        print(f"  ✗ 删除失败: {e}")
        return False


def remove_subtitle_from_video(directory: str, enable_pushplus: bool = False):
    """删除视频中的内嵌字幕流（指定单个视频 / 批量处理当前目录）
    
    Args:
        directory: 目录路径（用于批量处理）
        enable_pushplus: 是否启用推送通知（预留）
    """
    print("\n" + "=" * 60)
    print("删除视频内嵌字幕")
    print("=" * 60)
    
    mode = _select_subtitle_mode()
    
    if not check_ffmpeg():
        print("错误：FFmpeg 未安装，请先安装 FFmpeg")
        return
    
    if mode == "2":
        video_files = _find_videos_in_directory(directory)
        
        if not video_files:
            print(f"当前目录中未找到视频文件: {directory}")
            return
        
        print(f"\n找到 {len(video_files)} 个视频文件")
        confirm = input("批量处理将删除这些视频中的全部字幕流，确定继续吗？(y/N，默认N): ").strip().lower()
        if confirm not in ('y', 'yes'):
            print("已取消操作")
            return
        
        success_count = 0
        for i, video_path in enumerate(video_files, 1):
            print(f"\n[{i}/{len(video_files)}] 正在处理: {video_path.name}")
            if _remove_subtitles_from_single_video(video_path, interactive=False):
                success_count += 1
        
        print(f"\n批量处理完成，成功处理 {success_count}/{len(video_files)} 个视频")
        return
    
    video_path = input("请输入视频文件路径: ").strip()
    
    if not video_path:
        print("未输入视频路径")
        return
    
    video_path = Path(video_path)
    
    if not video_path.exists():
        print(f"文件不存在: {video_path}")
        return
    
    _remove_subtitles_from_single_video(video_path, interactive=True)
    
    print("\n操作完成")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="使用本地AI从视频生成字幕文件")
    parser.add_argument("directory", help="要处理的目录路径")
    parser.add_argument("-l", "--language", help="语言代码（默认：自动检测）")
    parser.add_argument("-m", "--model", default="medium", choices=["tiny", "base", "small", "medium", "large-v3"])
    parser.add_argument("-d", "--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("-f", "--format", default="ass", choices=["srt", "vtt", "ass", "sub", "txt", "json"])
    
    args = parser.parse_args()
    
    main(
        directory=args.directory,
        language=args.language,
        model_size=args.model,
        device=args.device,
        output_format=args.format
    )
