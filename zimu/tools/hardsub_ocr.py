# -*- coding: utf-8 -*-
"""识别视频画面文字（默认整帧任意位置，可配置仅底部字幕带），输出 ASS/其它字幕与诊断。"""
from __future__ import annotations

import bisect
import configparser
import difflib
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from tools.subtitle_tools import (SubtitleSegment, check_ffmpeg, detect_fps, generate_output,
                                  generate_srt, select_output_format)  # noqa: F401
from tools.subtitle_filter import clean_segments, load_filter_config


ALGORITHM_VERSION = 23
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".wmv", ".flv", ".webm", ".m4v", ".ts"}
LANGUAGE_ALIASES = {
    "0": "auto", "默认": "auto", "默认语言": "auto", "自动": "auto", "智能": "auto", "auto": "auto",
    "1": "zh", "中文": "zh", "中": "zh", "zh": "zh", "chinese": "zh",
    "2": "en", "英文": "en", "英语": "en", "en": "en", "english": "en",
    "3": "ja", "日文": "ja", "日语": "ja", "日": "ja", "ja": "ja", "japanese": "ja",
}
LANGUAGE_NAMES = {"auto": "默认语言", "zh": "中文", "en": "英文", "ja": "日文"}
# 文件名语言后缀（如 xxx.zh_CN.mp4 / xxx.Eng.mp4），仅作默认语言判定的兜底。
_FILENAME_LANGUAGE_SUFFIXES = {
    "zh_cn": "zh", "chs": "zh", "cht": "zh", "zh": "zh",
    "eng": "en", "en": "en",
    "jpn": "ja", "ja": "ja",
}
PROBE_FRAME_COUNT = 24


def _is_ascii_path(value: str | Path) -> bool:
    try:
        str(value).encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def _is_writable_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".write_test_{os.getpid()}"
        probe.write_bytes(b"ok")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


_ASCII_WORK_ROOT: Optional[Path] = None


def _ascii_work_root() -> Optional[Path]:
    """返回一个可写的纯 ASCII 工作目录，用于给中文路径做目录联接/缓存。"""
    global _ASCII_WORK_ROOT
    if _ASCII_WORK_ROOT is not None:
        return _ASCII_WORK_ROOT
    candidates: list[Path] = []
    drive = os.environ.get("SystemDrive", "C:")
    if _is_ascii_path(drive):
        candidates.append(Path(f"{drive}\\ProgramData\\ZimuSubtitleStudio"))
    for key in ("ALLUSERSPROFILE", "PUBLIC", "LOCALAPPDATA", "TEMP"):
        value = os.environ.get(key, "")
        if value and _is_ascii_path(value):
            candidates.append(Path(value) / "ZimuSubtitleStudio")
    for candidate in candidates:
        if _is_writable_dir(candidate):
            _ASCII_WORK_ROOT = candidate
            return candidate
    return None


def _ascii_cache_dir(models_root: str) -> Path:
    """PaddleX 缓存目录也必须是 ASCII 路径（中文目录会导致 C++ 读取空配置）。"""
    if models_root and _is_ascii_path(models_root):
        return Path(models_root)
    root = _ascii_work_root()
    if root is None:
        return Path(models_root)
    cache = root / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    return cache


def _ascii_model_dir(real_dir: str, category: str = "ocr") -> str:
    """把含中文的模型目录通过纯 ASCII 目录联接暴露给 Paddle C++ 推理引擎。

    Paddle Inference 在 Windows 上用窄字符路径读 inference.json，遇到中文路径会读到空内容，
    典型报错为 [json.exception.parse_error.101] ... attempting to parse an empty input。
    这里不改动用户目录：在纯 ASCII 目录创建 junction（失败时退化为复制）来规避。
    """
    if not real_dir or _is_ascii_path(real_dir):
        return real_dir
    target = Path(real_dir).resolve()
    root = _ascii_work_root()
    if root is None:
        raise RuntimeError(
            "程序或模型路径包含中文，且系统没有可用的纯英文临时目录；请把程序移动到纯英文路径后重试")
    digest = hashlib.sha1(str(target).casefold().encode("utf-8")).hexdigest()[:12]
    link = root / "links" / category / digest
    if link.is_dir() and any(link.glob("inference.*")):
        return str(link)
    # 清理可能残留的旧链接/旧复制目录
    try:
        if link.exists() or os.path.lexists(link):
            try:
                os.rmdir(link)  # junction / 空目录：只删链接本身，不动目标
            except OSError:
                if link.is_dir() and not os.path.islink(str(link)):
                    shutil.rmtree(link, ignore_errors=True)
    except OSError:
        pass
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode == 0 and link.is_dir() and any(link.glob("inference.*")):
            return str(link)
    except (OSError, subprocess.SubprocessError):
        pass
    # 兜底：目录链接不可用时复制到 ASCII 缓存目录
    try:
        link.mkdir(parents=True, exist_ok=True)
        for child in target.iterdir():
            destination = link / child.name
            if child.is_dir():
                shutil.copytree(child, destination, dirs_exist_ok=True)
            else:
                shutil.copy2(child, destination)
        if any(link.glob("inference.*")):
            return str(link)
    except OSError as exc:
        raise RuntimeError(f"无法为中文路径模型创建 ASCII 缓存（{link}）：{exc}") from exc
    raise RuntimeError(f"无法在 ASCII 路径创建模型缓存：{link}")


@dataclass
class OCRConfig:
    device: str = "gpu"
    # full = 整帧识别所有画面文字（任意位置/字号）；bottom = 只识别底部字幕带（旧行为）
    scan_scope: str = "full"
    bottom_ratio: float = 0.4
    min_confidence: float = 0.38
    sample_interval: float = 0.25
    ocr_batch_size: int = 16
    max_width: int = 1280
    save_review_images: bool = True
    detection_model_name: str = "PP-OCRv6_medium_det"
    recognition_model_name: str = "PP-OCRv6_medium_rec"
    detection_model_dir: str = ""
    recognition_model_dir: str = ""
    models_root: str = "models/hardsub_ocr"
    # 画面模型文件夹（下列结构）：<model_dir>/det、<model_dir>/rec，界面模型下拉框选中的就是它
    model_dir: str = ""


@dataclass
class OCRLine:
    text: str
    score: float
    box: tuple[float, float, float, float]
    frame_aspect: float = 1.0  # 视频高/宽，用于把归一化框还原为真实像素方向

    @property
    def center_y(self) -> float:
        return (self.box[1] + self.box[3]) / 2

    @property
    def is_vertical(self) -> bool:
        # 短竖列（2 字）像素高宽比可能只有 1.4 左右，阈值要低于长竖列；
        # 普通横排 2 字宽约为高的 2 倍（高/宽≈0.5），不会误判。
        return self.height * self.frame_aspect > self.width * 1.2

    @property
    def height(self) -> float:
        return max(0.001, self.box[3] - self.box[1])

    @property
    def width(self) -> float:
        return max(0.001, self.box[2] - self.box[0])


@dataclass
class Observation:
    time: float
    text: str
    key: str
    score: float
    lines: list[OCRLine] = field(default_factory=list)
    review_jpeg: Optional[bytes] = field(default=None, repr=False)

    @property
    def box(self) -> Optional[tuple[float, float, float, float]]:
        if not self.lines:
            return None
        return (
            min(line.box[0] for line in self.lines),
            min(line.box[1] for line in self.lines),
            max(line.box[2] for line in self.lines),
            max(line.box[3] for line in self.lines),
        )


@dataclass
class TextChoice:
    text: str
    confidence: float
    support: float
    needs_review: bool
    variants: list[dict]


@dataclass
class WorkSegment:
    observations: list[Observation]
    start_index: int
    end_index: int
    choice: TextChoice
    start: float = 0.0
    end: float = 0.0
    # 归一化坐标 (x1, y1, x2, y2)，用于 ASS 按原画面位置/字号排版
    box: Optional[tuple[float, float, float, float]] = None
    refined_start: list[Observation] = field(default_factory=list)
    refined_end: list[Observation] = field(default_factory=list)
    representatives: list[Observation] = field(default_factory=list)
    review_jpeg: Optional[bytes] = field(default=None, repr=False)
    review_reasons: list[str] = field(default_factory=list)
    boundary_diagnostics: dict = field(default_factory=dict)


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _resolve_project_path(value: str) -> str:
    path = Path(value)
    return str(path if path.is_absolute() else _project_root() / path)


def load_ocr_config() -> OCRConfig:
    config = OCRConfig()
    parser = configparser.ConfigParser()
    config_path = _project_root() / "config.ini"
    if config_path.exists():
        parser.read(config_path, encoding="utf-8")
    section = parser["hardsub_ocr"] if parser.has_section("hardsub_ocr") else {}
    for name in (
        "device", "scan_scope", "detection_model_name", "recognition_model_name",
        "detection_model_dir", "recognition_model_dir", "models_root", "model_dir",
    ):
        if name in section:
            setattr(config, name, section.get(name).strip())
    for name in ("bottom_ratio", "min_confidence", "sample_interval"):
        if name in section:
            setattr(config, name, section.getfloat(name))
    for name in ("ocr_batch_size", "max_width"):
        if name in section:
            setattr(config, name, section.getint(name))
    if "save_review_images" in section:
        config.save_review_images = section.getboolean("save_review_images")
    if config.scan_scope.lower() not in ("full", "bottom"):
        raise ValueError("hardsub_ocr.scan_scope 只能是 full 或 bottom")
    config.scan_scope = config.scan_scope.lower()
    if not 0.1 <= config.bottom_ratio <= 1.0:
        raise ValueError("hardsub_ocr.bottom_ratio 必须在 0.1 到 1.0 之间")
    if not 0.0 <= config.min_confidence <= 1.0:
        raise ValueError("hardsub_ocr.min_confidence 必须在 0.0 到 1.0 之间")
    if config.sample_interval <= 0 or config.ocr_batch_size <= 0 or config.max_width < 640:
        raise ValueError("硬字幕 OCR 的采样间隔、批大小或缩放宽度配置无效")
    config.models_root = _resolve_project_path(config.models_root)
    for name in ("detection_model_dir", "recognition_model_dir", "model_dir"):
        value = getattr(config, name)
        if value:
            setattr(config, name, _resolve_project_path(value))
    return config


def parse_language(value: str) -> str:
    normalized = value.strip().lower().replace("-", "_").replace("+", "_")
    normalized = re.sub(r"\s+", "", normalized)
    if normalized in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[normalized]
    # 支持界面/config.ini 扩展的其它语言代码（如 fr / de / rs_latin）
    if re.fullmatch(r"[a-z]{2,3}(?:_[a-z0-9]{2,8})?", normalized):
        return normalized
    raise ValueError("识别语言格式无效：请使用语言代码（如 zh / en / ja / fr）或默认语言")


def _normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(char for char in text if char.isalnum())


# 流媒体平台叠加横幅关键词，按 (品牌词) 匹配归一化文本。
# 归一化后 "NETFLIXシリーズ" → "netflixシリーズ"，子串 "netflix" 即可命中。
_STREAMING_OVERLAY_BRANDS = (
    "netflix",
    "hbo",
    "disney",
    "primevideo",
    "amazonprime",
    "hulu",
    "paramount",
    "appletv",
    "peacock",
    "paramountplus",
    "disneyplus",
)


def _is_streaming_overlay(text: str) -> bool:
    """检测一行是否为流媒体平台叠加横幅（非字幕主体，应拆分到独立轨道）。

    流媒体叠加横幅的典型模式：品牌名在行首 + 可选 CJK 后缀（如 シリーズ/剧集/影集）。
    要求：① 总长 ≤20 字符（叠加横幅极短）；② 以品牌名开头；③ 后缀全为 CJK（不含普通英文对白）。
    这样避免误伤正常对白如 "Netflix is great"（后缀含英文）、"I use hbo"（不以品牌开头）。
    """
    norm = _normalize_text(text).lower()
    n = len(norm)
    if n < 3 or n > 20:
        return False
    # 纯品牌词精确匹配（无后缀）
    if norm in ("hbo", "hboasia", "hbomax", "hbogo", "netflix", "disney",
                "hulu", "paramount", "appletv", "peacock", "primevideo"):
        return True
    # 品牌 + CJK 后缀
    for brand in _STREAMING_OVERLAY_BRANDS:
        if not norm.startswith(brand):
            continue
        suffix = norm[len(brand):]
        # 后缀必须全是 CJK（假名/汉字）或为空
        if suffix and not all('\u3040' <= c <= '\u9fff' for c in suffix):
            continue
        if n <= len(brand) + 10:
            return True
    return False


def _contains_latin(text: str) -> bool:
    return bool(re.search(r"[A-Za-z]", text))


def _contains_han(text: str) -> bool:
    return bool(re.search(r"[\u3400-\u9fff]", text))


def _contains_kana(text: str) -> bool:
    return bool(re.search(r"[\u3040-\u30ff]", text))


def _strip_kana_for_zh(text: str) -> str:
    """中文硬字幕常与画面里的日文背景文字粘连成同一行（如 "家にいておいしいもの这周腐烂掉的是谁?"），
    整行会因含假名被 _is_target_language 判为非中文而丢弃，导致中文内容彻底丢失。
    这里剥掉假名；若剩余汉字不足 2 个（纯日文行），则返回空串以便丢弃。
    """
    if not _contains_kana(text):
        return text
    stripped = re.sub(r"[\u3040-\u30ff]+", "", text)
    if len(re.findall(r"[\u3400-\u9fff]", stripped)) < 2:
        return ""
    return stripped


def _is_target_language(text: str, language: str) -> bool:
    # 语言探测阶段（any）不按语言过滤，保留全部文本用于判定语言。
    if language in ("any", "auto"):
        return bool(text.strip())
    latin, han, kana = _contains_latin(text), _contains_han(text), _contains_kana(text)
    if language == "en":
        return latin and not han and not kana
    if language == "zh":
        return han and not kana
    if language == "ja":
        return kana or (han and not latin)
    # 其它按 config.ini 扩展的语言代码：不做字符构成过滤，交由 OCR 模型与筛选规则处理
    return bool(text.strip())


def _classify_text_language(text: str) -> Optional[str]:
    """按单行文本的字符构成判断语言。"""
    kana = han = latin = 0
    for char in text:
        code = ord(char)
        if 0x3040 <= code <= 0x30FF:
            kana += 1
        elif 0x3400 <= code <= 0x9FFF or 0xF900 <= code <= 0xFAFF:
            han += 1
        elif ("a" <= char <= "z") or ("A" <= char <= "Z"):
            latin += 1
    if latin >= 4 and latin > 2 * (kana + han):
        return "en"
    if kana >= 2 and kana * 2 >= han:
        return "ja"
    if han >= 2:
        return "zh"
    if latin >= 2:
        return "en"
    if kana:
        return "ja"
    if han:
        return "zh"
    return None


def _guess_language(texts: list[str]) -> Optional[str]:
    """对多行文本逐行判定后投票，返回票数最多的语言。"""
    votes = {"zh": 0, "en": 0, "ja": 0}
    for text in texts:
        language = _classify_text_language(text)
        if language:
            votes[language] += 1
    if not any(votes.values()):
        return None
    return max(votes, key=lambda key: votes[key])


def _language_from_filename(stem: str) -> Optional[str]:
    """从文件名最后一个点后缀猜语言（xxx.zh_CN / xxx.Eng / xxx.Jpn），仅作兜底。"""
    if "." not in stem:
        return None
    suffix = stem.rsplit(".", 1)[-1].strip().casefold()
    return _FILENAME_LANGUAGE_SUFFIXES.get(suffix)


def _subtitle_temp_dir() -> Path:
    """OCR 附属文件（诊断 JSON / 复核截图）统一放在系统 TEMP，避免污染视频目录。"""
    directory = Path(tempfile.gettempdir()) / "Cursor_Tools_subtitles"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _resolve_subtitle_path(video_path: Path, extension: str) -> Path:
    """字幕写成 <视频名>.<扩展名>；若同名文件已存在则自动改名避让，绝不覆盖原字幕。"""
    extension = extension.lower().lstrip(".")
    target = video_path.with_name(f"{video_path.stem}.{extension}")
    if not target.exists():
        return target
    for index in range(1, 1000):
        suffix = ".ocr" if index == 1 else f".ocr{index}"
        candidate = video_path.with_name(f"{video_path.stem}{suffix}.{extension}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"同名字幕过多，无法为 {video_path.name} 选择输出名")


def _resolve_srt_path(video_path: Path) -> Path:
    """兼容旧调用：返回 <视频名>.srt 的可用路径。"""
    return _resolve_subtitle_path(video_path, "srt")


def _is_corner_line(line: OCRLine) -> bool:
    """单行是否紧贴画面左右角的台标/水印角标。

    必须同时是“小字”：竖排字幕往往又高又窄并贴近右侧边缘（如竖屏视频的右侧竖排对白），
    不能仅凭 x 坐标靠边就当成角标删掉。
    """
    box = line.box
    center_x = (box[0] + box[2]) / 2
    line_width = box[2] - box[0]
    line_height = box[3] - box[1]
    # 只有贴边的小字才可能是角标；字幕可能出现在画面任意位置，不能按固定 y 区域判断，
    # 也不应把正常大小的顶部/底部字幕误删（会再结合同帧字号上下文过滤）。
    if line_height > 0.10 or line_width >= 0.30:
        return False
    right_corner = box[2] > 0.94 and center_x > 0.76
    left_corner = box[0] < 0.06 and center_x < 0.24
    return right_corner or left_corner


def _is_corner_box(box: tuple[float, float, float, float]) -> bool:
    """按外接框判断整组文字是否是紧贴左右角的小字角标（竖排长句不算）。"""
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    if height > 0.10 or width >= 0.30:
        return False
    center_x = (left + right) / 2
    return (right > 0.94 and center_x > 0.76) or (left < 0.06 and center_x < 0.24)


def _watermark_key(line: OCRLine) -> tuple:
    """用于跨帧追踪同一水印的键：归一化文本 + 粗粒度位置。"""
    center_x = (line.box[0] + line.box[2]) / 2
    return (_normalize_text(line.text), round(center_x, 1), round(line.center_y, 1))


def _is_side_region(line: OCRLine) -> bool:
    center_x = (line.box[0] + line.box[2]) / 2
    return center_x < 0.30 or center_x > 0.70


def _detect_watermark_keys(per_frame_lines: list[list[OCRLine]], min_persistence: float = 0.65) -> set:
    """识别几乎整段视频持续出现在侧边区域的文本（台标/水印），返回需抑制的键集合。

    注意不能把阈值设得太低：动态漫画的气泡、左右侧字幕也会在侧边停留数秒，
    只有近似全程（>=85%）不变的同位置文字才按台标/水印抑制。
    """
    total = max(1, len(per_frame_lines))
    presence: dict[tuple, int] = {}
    for lines in per_frame_lines:
        seen: set[tuple] = set()
        for line in lines:
            if not _is_side_region(line) or len(_normalize_text(line.text)) < 2:
                continue
            # 只有侧边小字才可能是台标/水印；竖排字幕、大字对话气泡一律不参与
            if line.height > 0.10 or line.width > 0.45:
                continue
            seen.add(_watermark_key(line))
        for key in seen:
            presence[key] = presence.get(key, 0) + 1
    return {key for key, count in presence.items() if count / total >= min_persistence}


def _detect_static_overlay_keys(per_frame_lines: list[list[OCRLine]],
                                min_persistence: float = 0.65, min_frames: int = 20) -> set:
    """识别整段视频几乎一直停在同一位置的文字（台标/固定招牌/水印），任何区域都抑制。

    动态漫画气泡通常只停留几秒，连续 20 帧以上（约 6 秒）且 >=85% 采样帧都在同一位置
    才视为静态覆盖层，避免误删短片段中的正常气泡/字幕。
    """
    total = len(per_frame_lines)
    if total < min_frames:
        return set()
    presence: dict[tuple, int] = {}
    for lines in per_frame_lines:
        seen: set[tuple] = set()
        for line in lines:
            if len(_normalize_text(line.text)) < 2:
                continue
            # 只抑制“小而静止”的台标/固定文字，大字号/竖排字幕气泡自动放行
            if line.height > 0.14 or line.width > 0.60:
                continue
            seen.add(_watermark_key(line))
        for key in seen:
            presence[key] = presence.get(key, 0) + 1
    return {key for key, count in presence.items() if count / total >= min_persistence}


def _is_suppressed_watermark(line: OCRLine, watermark_keys: set) -> bool:
    """判断一行是否应作为水印抑制：精确命中持续性键，或邻近水印锚点且文本相似/子串。

    OCR 偶尔会把整行水印（如 "Maplestar|Patreon"）拆成残缺片段（如 "Maplestar"），
    这些片段出现率低、无法靠持续性直接检出，但它们在空间上紧贴持续性水印锚点、文本高度重叠，
    因此用「位置邻近 + 文本相似/子串」一并抑制。真实字幕通常居中，远离侧边水印锚点，不会误伤。
    """
    if not watermark_keys:
        return False
    if _watermark_key(line) in watermark_keys:
        return True
    line_text = _normalize_text(line.text)
    if len(line_text) < 2:
        return False
    center_x = (line.box[0] + line.box[2]) / 2
    center_y = line.center_y
    for anchor_text, anchor_x, anchor_y in watermark_keys:
        if abs(center_x - anchor_x) > 0.20 or abs(center_y - anchor_y) > 0.12:
            continue
        if _text_similarity(line_text, anchor_text) >= 0.45:
            return True
        if (len(line_text) >= 4 and line_text in anchor_text) or (
            len(anchor_text) >= 4 and anchor_text in line_text
        ):
            return True
    return False


def _detect_subtitle_band(per_frame_lines: list[list[OCRLine]]) -> Optional[tuple[float, float]]:
    """从全部采样帧的原始文本行估计字幕所在的垂直带（crop 坐标下的 center_y）。

    真实字幕稳定出现在画面底部，可能是单行或多行（观测中上行 center_y 约
    0.55–0.70，下行约 0.70–0.90）；OP 标题、店招、名牌等非字幕文本位于更靠上
    （center_y 更小，观测中 ≤0.40）的区域，与字幕之间有明显垂直间隔。
    取「最靠底部的显著峰」为锚，向上覆盖固定 reach 以容纳多行列的上行，
    再用 floor 兜底排除 ≤0.40 的噪声区。返回 (center, half_width)；
    没有任何文本行时返回 None。
    """
    centers: list[float] = []
    for lines in per_frame_lines:
        for line in lines:
            if _is_corner_line(line):
                continue
            centers.append(line.center_y)
    if not centers:
        return None
    bins: dict[float, int] = {}
    for center in centers:
        key = round(center / 0.05) * 0.05
        bins[key] = bins.get(key, 0) + 1
    max_count = max(bins.values())
    threshold = max(3, int(max_count * 0.15))
    significant = [key for key, count in bins.items() if count >= threshold]
    # 最靠底部（crop 坐标 center_y 最大）的显著峰作为字幕锚点。
    peak = max(significant) if significant else max(bins, key=bins.get)
    # 字幕上行距离底部峰最多约 0.44（本片 4 行叠字块：0.842 底部 -> 0.422 上行），
    # reach 留余量；floor 兜住更靠上的 OP 大字/店招。
    reach = 0.46
    # 噪声（OP 标题 / 店招 / 名牌）观测中 center_y ≤ 0.40，floor 兜底排除。
    # 但多行叠字的字幕块（如本片把 4 行提示框整块叠在底部）最上一行可低到 0.42，
    # floor 取 0.38 仍能挡住 0.30 以下的 OP 大字/店招，又能覆盖 4 行块的上行。
    floor = 0.38
    band_lo = max(floor, peak - reach)
    band_hi = 1.0
    center = (band_lo + band_hi) / 2.0
    half = (band_hi - band_lo) / 2.0
    if center < 0.40:
        # 显著峰不在画面下半部（例如全片几乎只有标题），回退到默认底部带。
        center, half = 0.75, 0.25
    return (round(center, 4), round(half, 4))


def _position_matches(first: Observation, second: Observation) -> bool:
    a, b = first.box, second.box
    if a is None or b is None:
        return True
    center_a, center_b = (a[1] + a[3]) / 2, (b[1] + b[3]) / 2
    if abs(center_a - center_b) > max(0.055, max(a[3] - a[1], b[3] - b[1])):
        return False
    intersection = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    narrower = max(0.001, min(a[2] - a[0], b[2] - b[0]))
    return intersection / narrower >= 0.2


def _text_similarity(first: str, second: str) -> float:
    if not first or not second:
        return 0.0
    return difflib.SequenceMatcher(None, first, second, autojunk=False).ratio()


def _key_contained(short_key: str, long_key: str) -> bool:
    """识别截断/多识别一行造成的包含关系（不把短巧合作误匹配）。"""
    if len(short_key) < 4:
        return False
    if short_key in long_key:
        return True
    if len(short_key) < 8:
        return False
    matcher = difflib.SequenceMatcher(None, short_key, long_key, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    return matched / len(short_key) >= 0.82


def _line_set_overlap(first_text: str, second_text: str) -> float:
    """多列/多行字幕：比较行集合的覆盖率，避免列顺序或漏识一列导致换轨。"""
    first_lines = [_normalize_text(part) for part in str(first_text).split("\n")]
    second_lines = [_normalize_text(part) for part in str(second_text).split("\n")]
    first_lines = [line for line in first_lines if line]
    second_lines = [line for line in second_lines if line]
    if not first_lines or not second_lines:
        return 0.0
    shorter, longer = (first_lines, second_lines) if len(first_lines) <= len(second_lines) else (second_lines, first_lines)
    matched = 0
    for line in shorter:
        if any(line == other or _text_similarity(line, other) >= 0.72
               or _key_contained(line, other) for other in longer):
            matched += 1
    return matched / len(shorter)


def _observation_orientation(obs: Observation) -> Optional[str]:
    """按逐行/逐列框的真实像素方向判断横排/竖排，混合或缺失返回 None。"""
    if not obs.lines:
        return None
    vertical = 0
    for line in obs.lines:
        if line.height * line.frame_aspect > line.width * 1.2:
            vertical += 1
    if vertical == len(obs.lines):
        return "v"
    if vertical == 0:
        return "h"
    return None


def _orientation_compatible(first: Observation, second: Observation) -> bool:
    first_orientation = _observation_orientation(first)
    second_orientation = _observation_orientation(second)
    if first_orientation and second_orientation and first_orientation != second_orientation:
        return False
    return True


def _observations_match(first: Observation, second: Observation) -> bool:
    if not first.key or not second.key:
        return first.key == second.key
    if not _orientation_compatible(first, second):
        return False
    if first.key == second.key:
        return _position_matches(first, second)
    shortest = min(len(first.key), len(second.key))
    if shortest <= 4 or not _position_matches(first, second):
        return False
    if _key_contained(first.key, second.key) or _key_contained(second.key, first.key):
        return True
    if ("\n" in first.text or "\n" in second.text) and _line_set_overlap(first.text, second.text) >= 0.6:
        return True
    threshold = 0.86 if shortest < 12 else 0.76
    return _text_similarity(first.key, second.key) >= threshold


def _observation_matches_text(observation: Observation, text: str) -> bool:
    target = _normalize_text(text)
    if not observation.key or not target:
        return False
    if observation.key == target:
        return True
    shortest = min(len(observation.key), len(target))
    if shortest <= 4:
        return False
    threshold = 0.88 if shortest < 12 else 0.82
    return _text_similarity(observation.key, target) >= threshold


def _choose_text(observations: list[Observation]) -> TextChoice:
    nonempty = [obs for obs in observations if obs.text.strip()]
    if not nonempty:
        return TextChoice("", 0.0, 0.0, True, [])
    variants: dict[str, dict] = {}
    for obs in nonempty:
        entry = variants.setdefault(obs.key, {"texts": [], "count": 0, "weight": 0.0, "scores": []})
        entry["texts"].append(obs.text.strip())
        entry["count"] += 1
        entry["weight"] += max(0.05, obs.score)
        entry["scores"].append(obs.score)
    total_weight = sum(item["weight"] for item in variants.values())
    best_key, best_score = "", float("inf")
    for candidate, item in variants.items():
        cost = 0.0
        for other_key, other in variants.items():
            distance = 1.0 - _text_similarity(candidate, other_key)
            cost += other["weight"] * distance
        score = cost - 0.20 * item["weight"]
        if score < best_score - 1e-9 or (
            abs(score - best_score) <= 1e-9 and item["weight"] > variants[best_key]["weight"]
        ):
            best_key, best_score = candidate, score
    selected = variants[best_key]
    # 同一识别结果的不同写法（如是否带「」、是否保留竖排换行）：置信度接近时
    # 优先保留换行/标点更完整的版本，避免丢失竖排列结构或让字号估算偏大
    peak_score = max(selected["scores"])
    max_breaks = max(text.count("\n") for text in selected["texts"])
    if max_breaks > 0:
        # 同一归一化文本只要有一帧识别出多列/多行换行，就保留分行结构
        candidates = [index for index, text in enumerate(selected["texts"])
                      if text.count("\n") == max_breaks]
    else:
        candidates = [
            index for index, score in enumerate(selected["scores"]) if score >= peak_score - 0.05]
    representative_index = max(
        candidates,
        key=lambda index: (selected["texts"][index].count("\n"),
                           len(selected["texts"][index]),
                           selected["scores"][index]),
    )
    support = selected["weight"] / max(total_weight, 1e-6)
    confidence = sum(selected["scores"]) / len(selected["scores"])
    diagnostics = []
    for item in sorted(variants.values(), key=lambda value: (-value["weight"], value["texts"][0])):
        best_text = item["texts"][max(range(len(item["texts"])), key=lambda i: item["scores"][i])]
        diagnostics.append({
            "text": best_text,
            "count": item["count"],
            "mean_confidence": round(sum(item["scores"]) / len(item["scores"]), 6),
            "support": round(item["weight"] / max(total_weight, 1e-6), 6),
        })
    needs_review = confidence < 0.84 or support < 0.60 or len(nonempty) <= 1
    return TextChoice(selected["texts"][representative_index], confidence, support, needs_review, diagnostics)


def _compute_segment_box(observations: list[Observation], text: str) -> Optional[tuple[float, float, float, float]]:
    """按字幕各行文本跨帧收集检测框并取中位数，返回整块文字的归一化外接框。"""
    targets = [_normalize_text(part) for part in text.split("\n") if part.strip()]
    if not targets:
        return None
    per_target: list[list[tuple[float, float, float, float]]] = [[] for _ in targets]
    for obs in observations:
        for line in obs.lines:
            norm = _normalize_text(line.text)
            if not norm:
                continue
            best_index, best_score = -1, 0.0
            for index, target in enumerate(targets):
                if norm == target:
                    best_index, best_score = index, 1.0
                    break
                score = _text_similarity(norm, target)
                if score > best_score:
                    best_index, best_score = index, score
            if best_index >= 0 and best_score >= 0.72:
                per_target[best_index].append(line.box)
    boxes: list[tuple[float, float, float, float]] = []
    for collected in per_target:
        if collected:
            boxes.append(tuple(sorted(item[axis] for item in collected)[len(collected) // 2]
                               for axis in range(4)))
    if boxes and len(boxes) == len(targets):
        return (
            min(box[0] for box in boxes), min(box[1] for box in boxes),
            max(box[2] for box in boxes), max(box[3] for box in boxes),
        )
    # 有列/行没匹配到（例如个别帧漏识一列或文字差异较大）时，改用整块观测框的中位数，
    # 绝不能只拿部分列拼出错误宽度，否则字号和列位置都会偏。
    fallback = [obs.box for obs in observations if obs.box is not None]
    if not fallback:
        return None
    fallback = sorted(fallback, key=lambda box: (box[3] - box[1]) * (box[2] - box[0]))
    return fallback[len(fallback) // 2]


def _build_segments(observations: list[Observation], video_end: float,
                    sample_times: Optional[list[float]] = None) -> list[WorkSegment]:
    """多轨并发追踪：支持同一时间出现多个对话气泡/多路画面文字，各自独立成段并保留坐标。

    每帧可能发出多条 Observation（例如动态漫画同一画面上的多个气泡）。这里维护多条
    并行 track，按「空间重叠 + 文本相似」一对一匹配；轨道在连续缺失超过阈值后结束。
    每条 track 的结束时间仍取完整采样时间轴中“消失后的下一帧”，不会拖到下一句。
    """
    if not observations:
        return []

    # 按时间戳分帧（保留原始观测顺序，同一帧可有多条 Observation）
    frames: list[tuple[float, list[tuple[int, Observation]]]] = []
    for obs_index, obs in enumerate(observations):
        if frames and abs(obs.time - frames[-1][0]) <= 1e-6:
            frames[-1][1].append((obs_index, obs))
        else:
            frames.append((obs.time, [(obs_index, obs)]))

    if sample_times and len(sample_times) >= 2:
        diffs = sorted(b - a for a, b in zip(sample_times, sample_times[1:]) if b > a)
        sample_interval = diffs[len(diffs) // 2] if diffs else 0.25
    else:
        sample_interval = 0.25
    max_gap = max(0.7, sample_interval * 2.6)

    def _distance(a: Observation, b: Observation) -> float:
        if a.box is None or b.box is None:
            return 0.0
        ax, ay = (a.box[0] + a.box[2]) / 2, (a.box[1] + a.box[3]) / 2
        bx, by = (b.box[0] + b.box[2]) / 2, (b.box[1] + b.box[3]) / 2
        return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5

    def _positions_near(first: Observation, second: Observation) -> bool:
        if first.box is None or second.box is None:
            return True
        ax, ay = (first.box[0] + first.box[2]) / 2, (first.box[1] + first.box[3]) / 2
        bx, by = (second.box[0] + second.box[2]) / 2, (second.box[1] + second.box[3]) / 2
        return abs(ax - bx) <= 0.18 and abs(ay - by) <= 0.25

    def _match_score(track: dict, obs: Observation) -> Optional[float]:
        last = track["last"]
        text_similarity = _text_similarity(last.key, obs.key)
        if _observations_match(last, obs):
            return 2.0 + text_similarity - min(_distance(last, obs), 2.0) * 0.15
        # 漫画分镜平移/气泡移动时位置会变：同文本高相似且空间距离合理时允许接续；
        # 不能跨屏远距离接续，否则前后两条文本相同但位置不同的独立字幕会被吞成一条。
        if last.key and obs.key and _positions_near(last, obs) and _orientation_compatible(last, obs):
            shortest = min(len(last.key), len(obs.key))
            threshold = 0.92 if shortest < 12 else 0.86
            if shortest >= 4 and text_similarity >= threshold:
                return 1.0 + text_similarity
        return None

    tracks: list[dict] = []
    finished: list[dict] = []

    for frame_time, frame_observations in frames:
        # 长时间未再出现的轨道结束
        for track in list(tracks):
            if frame_time - track["last_time"] > max_gap:
                tracks.remove(track)
                finished.append(track)

        pairs: list[tuple[float, int, int]] = []
        for obs_position, (_, obs) in enumerate(frame_observations):
            if not obs.text.strip():
                continue
            for track_index, track in enumerate(tracks):
                score = _match_score(track, obs)
                if score is not None:
                    pairs.append((score, obs_position, track_index))
        pairs.sort(key=lambda item: item[0], reverse=True)
        assigned_observation: dict[int, int] = {}
        assigned_tracks: set[int] = set()
        for _, obs_position, track_index in pairs:
            if obs_position in assigned_observation or track_index in assigned_tracks:
                continue
            assigned_observation[obs_position] = track_index
            assigned_tracks.add(track_index)

        new_tracks: list[dict] = []
        for obs_position, (obs_index, obs) in enumerate(frame_observations):
            if not obs.text.strip():
                continue
            if obs_position in assigned_observation:
                track = tracks[assigned_observation[obs_position]]
                track["members"].append((obs_index, obs))
                track["last"] = obs
                track["last_time"] = obs.time
            else:
                new_tracks.append({
                    "members": [(obs_index, obs)],
                    "last": obs,
                    "last_time": obs.time,
                })
        tracks.extend(new_tracks)

    finished.extend(tracks)

    segments: list[WorkSegment] = []
    for track in finished:
        group = track["members"]
        members = [obs for _, obs in group if obs.text.strip()]
        if not members:
            continue
        choice = _choose_text(members)
        text_key = _normalize_text(choice.text)
        span = members[-1].time - members[0].time
        centers: list[tuple[float, float]] = []
        for obs in members:
            box = obs.box
            if box is not None:
                centers.append(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
        drift = 0.0
        if len(centers) >= 2:
            drift = max(
                ((cx - centers[0][0]) ** 2 + (cy - centers[0][1]) ** 2) ** 0.5
                for cx, cy in centers[1:])
        # 只出现在一个采样帧上的文字视为转场/闪烁误检：真实字幕至少持续数个采样帧
        if len(members) == 1:
            continue
        if len(members) <= 2 and len(text_key) <= 4 and choice.confidence < 0.75:
            continue
        # 稳定字幕在整段显示期间位置基本固定、文字一致；动态装饰物会被 OCR 误识成短文字，
        # 但其检测框随时间明显移动/文字短暂，应按“运动/短暂”过滤，而不是按字符数一刀切。
        if len(text_key) <= 1 and (len(members) < 3 or span < 0.8):
            continue
        if len(text_key) <= 6 and drift > 0.075:
            continue
        if len(members) <= 2 and span < 0.55 and len(text_key) <= 4 and choice.confidence < 0.90:
            continue
        first_time = members[0].time
        last_time = members[-1].time
        if sample_times:
            # 在“上一次空白采样 / 下一次空白采样”与首末出现采样之间取中点，
            # 避免整段起止时间系统性晚一个采样间隔（默认 0.25s）。
            first_pos = bisect.bisect_left(sample_times, first_time - 1e-6)
            prev_time = (sample_times[first_pos - 1] if first_pos > 0
                         else max(0.0, first_time - sample_interval))
            start_time = max(0.0, (max(prev_time, first_time - sample_interval) + first_time) / 2)
            # 用完整采样帧时间轴找“下一帧”（包含空白帧），避免字幕拖到下一句
            position = bisect.bisect_right(sample_times, last_time + 1e-6)
            next_time = sample_times[position] if position < len(sample_times) else video_end
            next_time = min(next_time, video_end)
            if position >= len(sample_times):
                end_time = video_end
            else:
                end_time = (last_time + min(next_time, last_time + sample_interval)) / 2
        else:
            start_time = max(0.0, first_time - sample_interval / 2)
            later_times = [obs.time for obs in observations if obs.time > last_time + 1e-6]
            next_time = min(later_times) if later_times else video_end
            end_time = (last_time + min(next_time, last_time + sample_interval)) / 2
        if next_time <= start_time:
            continue
        segment = WorkSegment(
            observations=[obs for _, obs in group], start_index=group[0][0],
            end_index=group[-1][0], choice=choice, start=start_time, end=end_time,
            box=_compute_segment_box(members, choice.text),
        )
        segments.append(segment)
    segments.sort(key=lambda item: (item.start, item.end,
                                    item.box[1] if item.box is not None else 0.0))
    return segments


def _split_streaming_overlay_segments(segments: list[WorkSegment]) -> list[WorkSegment]:
    """v13 后处理：拆分被合并的 streaming overlay + 主字幕。

    同一个 cy 簇里的 NETFLIX シリーズ / HBO / Disney+ 等流媒体叠加横幅与主字幕
    因垂直间隙很小会被 cy-gap 分组链合并成一条 WorkSegment，其 choice.text 以
    换行分隔同时包含 overlay 和主字幕两行。本函数识别这种混合段，按换行拆成多个
    子段——overlay 行和主字幕行各自成段，timing 相同。

    只拆出：段文本按 \\n 拆分后，overlay 行与非 overlay 行都至少 1 条。
    全部是 overlay 或全部是非 overlay 的段保持原样。
    """
    out: list[WorkSegment] = []
    for seg in segments:
        text = seg.choice.text
        lines = text.split("\n")
        if len(lines) <= 1:
            out.append(seg)
            continue
        overlay_lines = [line for line in lines if _is_streaming_overlay(line)]
        regular_lines = [line for line in lines if not _is_streaming_overlay(line)]
        if not overlay_lines or not regular_lines:
            out.append(seg)
            continue
        # 真正需要拆分：分别创建两个段，时间相同。
        overlay_text = "\n".join(overlay_lines)
        regular_text = "\n".join(regular_lines)

        def _make_split(text_content: str) -> WorkSegment:
            choice = TextChoice(text_content, seg.choice.confidence, seg.choice.support,
                                False, seg.choice.variants)
            split = WorkSegment(
                observations=seg.observations,
                start_index=seg.start_index, end_index=seg.end_index,
                choice=choice, start=seg.start, end=seg.end,
                box=_compute_segment_box(seg.observations, text_content) or seg.box,
            )
            split.boundary_diagnostics = dict(seg.boundary_diagnostics)
            split.review_reasons = list(seg.review_reasons)
            return split

        # 按 bottom cy 排序：overlay 通常在更靠底部，先输出
        if any(_is_streaming_overlay(line) for line in lines[-len(overlay_lines):]):
            out.append(_make_split("\n".join(overlay_lines)))
            out.append(_make_split("\n".join(regular_lines)))
        else:
            out.append(_make_split("\n".join(regular_lines)))
            out.append(_make_split("\n".join(overlay_lines)))
    return out


def _ocr_segments_spatially_close(first, second) -> bool:
    if first is None or second is None:
        return True
    first_cx, first_cy = (first[0] + first[2]) / 2, (first[1] + first[3]) / 2
    second_cx, second_cy = (second[0] + second[2]) / 2, (second[1] + second[3]) / 2
    return abs(first_cx - second_cx) <= 0.16 and abs(first_cy - second_cy) <= 0.28


def _merge_overlapping_ocr_segments(segments: list[WorkSegment]) -> list[WorkSegment]:
    """合并同一位置、内容相近但被拆成多条轨道的重叠/紧邻段。

    画面 OCR 每帧对多列竖排的识别顺序、漏识一列或个别错字都会造成相似文本
    被判为新轨道，输出成多条互相重叠的短字幕（同一句断断续续、闪烁）。
    这里按「时间重叠或紧邻 + 空间接近 + 文本高相似/包含/行集合重合」合并，
    并优先保留内容更完整、置信度更高的文本，保证一句字幕时间连续。
    """
    def preference(segment: WorkSegment) -> tuple:
        raw_text = segment.choice.text.strip()
        return (raw_text.count("\n"), len(_normalize_text(raw_text)), len(raw_text),
                segment.choice.confidence * max(0.1, segment.choice.support),
                segment.end - segment.start)

    def texts_related(first: WorkSegment, second: WorkSegment) -> tuple[bool, bool]:
        first_key = _normalize_text(first.choice.text)
        second_key = _normalize_text(second.choice.text)
        if not first_key or not second_key:
            return False, False
        shortest = min(len(first_key), len(second_key))
        similarity = _text_similarity(first_key, second_key)
        contained = _key_contained(first_key, second_key) or _key_contained(second_key, first_key)
        line_overlap = _line_set_overlap(first.choice.text, second.choice.text)
        strong = contained or line_overlap >= 0.72 or similarity >= 0.80
        return (similarity >= 0.60 and shortest >= 3) or contained or line_overlap >= 0.55, strong

    ordered = sorted(segments, key=lambda item: (item.start, item.end))
    for _ in range(4):
        merged: list[WorkSegment] = []
        changed = False
        for segment in ordered:
            target = None
            for previous in reversed(merged):
                if segment.start > previous.end + 0.12:
                    break
                overlap = min(segment.end, previous.end) - max(segment.start, previous.start)
                min_duration = max(0.05, min(segment.end - segment.start,
                                              previous.end - previous.start))
                related, strong = texts_related(previous, segment)
                if not related:
                    continue
                if not _ocr_segments_spatially_close(previous.box, segment.box):
                    continue
                if (previous.observations and segment.observations
                        and not _orientation_compatible(previous.observations[-1], segment.observations[0])):
                    continue
                if overlap > 0:
                    if overlap < min_duration * 0.35:
                        continue
                else:
                    touching = (abs(segment.start - previous.end) <= 0.09
                                or abs(previous.start - segment.end) <= 0.09)
                    if not (touching and strong):
                        continue
                target = previous
                break
            if target is None:
                merged.append(segment)
                continue
            winner = target if preference(target) >= preference(segment) else segment
            loser = segment if winner is target else target
            old_box, segment_box = target.box, segment.box
            target.start = min(target.start, segment.start)
            target.end = max(target.end, segment.end)
            target.start_index = min(target.start_index, segment.start_index)
            target.end_index = max(target.end_index, segment.end_index)
            target.observations = sorted(
                list({id(obs): obs for obs in (list(target.observations) + list(segment.observations))}.values()),
                key=lambda obs: obs.time)
            if winner.choice.text.strip():
                variants = list(winner.choice.variants)
                for item in loser.choice.variants:
                    if all(item.get("text") != existing.get("text") for existing in variants):
                        variants.append(item)
                target.choice = TextChoice(
                    winner.choice.text, winner.choice.confidence,
                    winner.choice.support, winner.choice.needs_review, variants)
            if old_box is not None and segment_box is not None:
                target.box = (
                    min(old_box[0], segment_box[0]), min(old_box[1], segment_box[1]),
                    max(old_box[2], segment_box[2]), max(old_box[3], segment_box[3]))
            elif winner.box is not None:
                target.box = winner.box
            elif segment_box is not None:
                target.box = segment_box
            changed = True
        ordered = sorted(merged, key=lambda item: (item.start, item.end))
        if not changed:
            break
    return ordered


def _result_payload(result) -> dict:
    if isinstance(result, dict):
        return result.get("res", result)
    try:
        payload = result.json
        if callable(payload):
            payload = payload()
        if isinstance(payload, dict):
            return payload.get("res", payload)
    except Exception:
        pass
    try:
        return {key: result[key] for key in result}
    except Exception as exc:
        raise RuntimeError(f"无法解析 PaddleOCR 结果：{type(result)!r}") from exc


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return value.tolist()
    return list(value)


class HardSubtitleOCR:
    def __init__(self, config: OCRConfig, language: str):
        self.config = config
        self.language = language
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com/")
        cache_home = _ascii_cache_dir(config.models_root)
        cache_home.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(cache_home))
        if not _is_ascii_path(os.environ.get("PADDLE_PDX_CACHE_HOME", "")):
            os.environ["PADDLE_PDX_CACHE_HOME"] = str(cache_home)
        Path(config.models_root).mkdir(parents=True, exist_ok=True)
        self.engine_kind = "paddle"
        self._manga = None
        self.device = "cpu"
        self.device_label = "CPU"
        self.device_note = ""
        self._watermark_keys: set = set()
        self._subtitle_band: Optional[tuple[float, float]] = None
        # PP-OCRv6-Manga ONNX 模型：艺术字/竖排日文、中文增强；不依赖 Paddle
        if config.model_dir:
            manga_dir = Path(config.model_dir)
            if (manga_dir / "det" / "manga_det.onnx").is_file() and (
                    manga_dir / "rec" / "manga_rec.onnx").is_file():
                from tools.manga_ocr import MangaOCR
                self._manga = MangaOCR(manga_dir)
                self.engine_kind = "manga"
                self.device_label = getattr(self._manga, "device_label", "CPU (PP-OCRv6-Manga ONNX)")
                provider_text = "GPU" if "GPU" in self.device_label else "CPU"
                self.device_note = f"已加载 PP-OCRv6-Manga（艺术字/竖排增强，{provider_text} ONNX 推理）"
                self._ocr_class = None
                self._ocr_kwargs = {}
                try:
                    self.runtime_versions = {"onnxruntime": importlib.metadata.version("onnxruntime")}
                except importlib.metadata.PackageNotFoundError:
                    self.runtime_versions = {"onnxruntime": "unknown"}
                return
        try:
            # 先加载 torch（若已安装）：torch 与 Paddle 带同名 CUDA/cuDNN DLL，
            # 若先加载 Paddle，再由 modelscope 触发导入 torch，会因 DLL 冲突报 WinError 127
            try:
                import torch  # noqa: F401
            except (ImportError, OSError):
                pass
            import paddle
            from paddleocr import PaddleOCR
        except (ImportError, OSError) as exc:
            import sys as _sys
            py_ver = _sys.version_info[:2]
            lines = [
                f"缺少硬字幕识别依赖（当前 Python {py_ver[0]}.{py_ver[1]}，解释器：{_sys.executable}）。",
                "注意：paddlepaddle-gpu 不在标准 PyPI，需从 Paddle 官方源安装（3.3.0 提供 cp313 win 轮子）。",
                "请按以下方式之一处理：",
                "  ① 在当前环境安装（与你当前解释器对应）：",
                f"       \"{_sys.executable}\" -m pip install paddlepaddle-gpu==3.3.0 --index-url https://www.paddlepaddle.org.cn/packages/stable/cu126/",
                f"       \"{_sys.executable}\" -m pip install paddleocr==3.7.0 av==16.1.0",
                "  ② 或切换到已装好全套依赖的 Anaconda base 环境（Python 3.11）：",
                "       conda activate base && python main.py",
                "       （base 已验证：paddle 3.3.0 / paddleocr 3.7.0 / av 16.1.0 / CUDA 12.6，GPU 可用）",
            ]
            if isinstance(exc, OSError):
                lines += [
                    f"底层错误：{exc}",
                    "若为 WinError 127/126，多为 torch 与 Paddle 的 CUDA/cuDNN DLL 冲突，请先统一两者的 CUDA 依赖版本。",
                ]
            raise RuntimeError("\n".join(lines)) from exc
        device = config.device.strip().lower()
        pre_note = ""
        if device == "auto":
            device = "gpu" if paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0 else "cpu"
        if device.startswith("gpu") and (not paddle.device.is_compiled_with_cuda()
                                         or paddle.device.cuda.device_count() < 1):
            # 没有可用 N 卡时也保证能跑完（CPU 很慢，但不至于整批失败）
            device = "cpu"
            pre_note = "未检测到可用 NVIDIA 显卡，已改用 CPU 识别（速度会慢很多）。"
        kwargs = {
            "text_detection_model_name": config.detection_model_name,
            "text_recognition_model_name": config.recognition_model_name,
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
            "device": device,
            "text_recognition_batch_size": config.ocr_batch_size,
        }
        if device == "cpu":
            kwargs["enable_mkldnn"] = False
        # 画面模型文件夹里可以放 model.json 指定模型名（换用其它 PaddleOCR 模型时用）
        if config.model_dir:
            meta_path = Path(config.model_dir) / "model.json"
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    for key in ("detection_model_name", "recognition_model_name"):
                        if meta.get(key):
                            kwargs["text_detection_model_name" if key == "detection_model_name"
                                   else "text_recognition_model_name"] = str(meta[key])
                            setattr(config, key, str(meta[key]))
                except (OSError, ValueError):
                    pass
        det_dir = self._existing_model_dir(config.detection_model_dir, config.detection_model_name, "det")
        rec_dir = self._existing_model_dir(config.recognition_model_dir, config.recognition_model_name, "rec")
        if det_dir:
            det_dir = _ascii_model_dir(det_dir, "ocr")
            kwargs["text_detection_model_dir"] = det_dir
        if rec_dir:
            rec_dir = _ascii_model_dir(rec_dir, "ocr")
            kwargs["text_recognition_model_dir"] = rec_dir
        if det_dir and rec_dir:
            os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        self.device = device
        try:
            paddle_version = importlib.metadata.version("paddlepaddle-gpu")
        except importlib.metadata.PackageNotFoundError:
            paddle_version = importlib.metadata.version("paddlepaddle")
        self.runtime_versions = {
            "paddlepaddle": paddle_version,
            "paddleocr": importlib.metadata.version("paddleocr"),
            "av": importlib.metadata.version("av"),
        }
        self._ocr_class = PaddleOCR
        self._ocr_kwargs = kwargs
        self.device_note = pre_note
        if device.startswith("gpu"):
            try:
                gpu_name = paddle.device.cuda.get_device_name(0)
                major, minor = paddle.device.cuda.get_device_capability(0)
                self.device_label = f"GPU {gpu_name} (sm_{major}{minor})"
            except Exception:  # noqa: BLE001
                self.device_label = "GPU"
        try:
            self.ocr = PaddleOCR(**kwargs)
        except Exception as exc:  # noqa: BLE001
            if not device.startswith("gpu"):
                raise
            # 某些显卡（驱动过旧、算力不受支持）初始化即失败：自动退回 CPU，保证能跑完
            self.device_note = f"GPU 初始化失败，已自动改用 CPU（识别会明显变慢）：{exc}"
            self.device = "cpu"
            self.device_label = "CPU"
            self._ocr_kwargs = dict(kwargs, device="cpu", enable_mkldnn=False)
            self.ocr = PaddleOCR(**self._ocr_kwargs)
    def _existing_model_dir(self, configured: str, model_name: str, subfolder: str = "det") -> str:
        candidates = [configured] if configured else []
        if self.config.model_dir:
            candidates.append(str(Path(self.config.model_dir) / subfolder))
        candidates.append(str(Path(self.config.models_root) / "official_models" / model_name))
        for candidate in candidates:
            if candidate and Path(candidate).is_dir() and any(Path(candidate).glob("inference.*")):
                return candidate
        return ""

    def _predict(self, images: list[np.ndarray]) -> list[dict]:
        if self.engine_kind == "manga" and self._manga is not None:
            payloads = []
            for image in images:
                texts, scores, boxes = self._manga.recognize(image)
                payloads.append({"rec_texts": texts, "rec_scores": scores, "rec_boxes": boxes})
            return payloads
        try:
            results = self.ocr.predict(input=images)
        except Exception as exc:  # noqa: BLE001
            if not str(self.device).startswith("gpu"):
                raise
            # 内核缺失（如新型显卡）通常在首次推理才暴露：改为 CPU 重试一次
            self.device_note = f"GPU 推理失败，已自动改用 CPU（识别会明显变慢）：{exc}"
            self.device = "cpu"
            self.device_label = "CPU"
            self._ocr_kwargs = dict(self._ocr_kwargs, device="cpu", enable_mkldnn=False)
            self.ocr = self._ocr_class(**self._ocr_kwargs)
            results = self.ocr.predict(input=images)
        return [_result_payload(result) for result in results]

    def _extract_raw_lines(self, image: np.ndarray, payload: dict) -> list[OCRLine]:
        """提取单帧的候选文本行（语言/置信度/框归一化），尚未做角标与水印过滤，便于跨帧统计持续性。"""
        texts = _as_list(payload.get("rec_texts"))
        scores = _as_list(payload.get("rec_scores"))
        boxes = _as_list(payload.get("rec_boxes"))
        polys = _as_list(payload.get("rec_polys"))
        height, width = image.shape[:2]
        lines: list[OCRLine] = []
        for index, raw_text in enumerate(texts):
            text = str(raw_text).strip()
            if not text:
                continue
            if self.language == "zh":
                text = _strip_kana_for_zh(text)
            if not text or not _is_target_language(text, self.language):
                continue
            if not any(char.isalnum() for char in text):
                continue  # 误检控制：过滤纯符号/装饰线
            score = float(scores[index]) if index < len(scores) else 0.0
            if score < self.config.min_confidence:
                continue
            raw_box = boxes[index] if index < len(boxes) else None
            if raw_box is None and index < len(polys):
                points = np.asarray(polys[index], dtype=np.float32).reshape(-1, 2)
                if points.size:
                    raw_box = [points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max()]
            if raw_box is None:
                continue
            flat = np.asarray(raw_box, dtype=np.float32).reshape(-1)
            if flat.size < 4:
                continue
            x1, y1, x2, y2 = map(float, flat[:4])
            # bottom 模式输入是底部裁剪图，这里换算回整帧归一化坐标，保证 ASS 定位一致
            offset_y = 0.0 if self.config.scan_scope == "full" else 1.0 - self.config.bottom_ratio
            scale_y = 1.0 if self.config.scan_scope == "full" else self.config.bottom_ratio
            box = (
                max(0.0, min(1.0, min(x1, x2) / width)),
                max(0.0, min(1.0, offset_y + min(y1, y2) / height * scale_y)),
                max(0.0, min(1.0, max(x1, x2) / width)),
                max(0.0, min(1.0, offset_y + max(y1, y2) / height * scale_y)),
            )
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            lines.append(OCRLine(text, score, box, frame_aspect=height / max(1, width)))
        return lines

    def _build_observations(self, timestamp: float, raw_lines: list[OCRLine],
                            watermark_keys: Optional[set] = None) -> list[Observation]:
        """每帧返回一组 Observation（每个独立的 cy 簇一个），不再把多轨视频层强行合并。"""
        # 贴边角标只有在明显小于本帧主文字时才按角标删除；正常字幕无论出现在
        # 画面哪个位置都保留（静态台标另有跨帧持续性水印检测兜底）。
        if raw_lines:
            # 角标参照应使用同方向主文字高度：同帧存在很高的竖排字幕时，
            # 不能用竖排高度去压低正常的小号横排字幕（否则会误删右下/左下正常横排多行）。
            horizontal_heights = [line.height for line in raw_lines
                                  if not line.is_vertical]
            vertical_heights = [line.height for line in raw_lines
                                if line.is_vertical]
            horizontal_dominant = max(horizontal_heights) if horizontal_heights else 0.0
            vertical_dominant = max(vertical_heights) if vertical_heights else 0.0
            lines = []
            for line in raw_lines:
                dominant = (vertical_dominant if line.is_vertical
                            else horizontal_dominant)
                if _is_corner_line(line) and dominant > 0 and line.height < dominant * 0.65:
                    continue
                lines.append(line)
        else:
            lines = []
        if watermark_keys:
            lines = [line for line in lines if not _is_suppressed_watermark(line, watermark_keys)]
        # 字幕带过滤：只保留落在估计字幕垂直带内的行，排除 OP 标题、店招、名牌等上方文本，
        # 避免它们被行分组的小间隙链污染进下方字幕（“雷同字幕”的根因）。
        band = getattr(self, "_subtitle_band", None)
        if self.config.scan_scope == "bottom" and band is not None:
            band_center, band_half = band
            lines = [line for line in lines
                     if band_center - band_half <= line.center_y <= band_center + band_half]
        # 过滤行高异常大的行（标题卡 / 大字招牌），避免其吸走远处行。
        # full 模式允许更大字号/艺术字；bottom 模式沿用 0.30 防止粘连背景字误杀字幕。
        height_limit = 0.65 if self.config.scan_scope == "full" else 0.30

        def height_ok(line: OCRLine) -> bool:
            # 竖排字幕可能占满画面高度（实测 right.mp4 单列从 y=0.025 延伸到 0.96），
            # 不能用 0.90 上限裁掉，否则整句高竖排字幕会被当成异常行全部漏识。
            limit = 0.995 if line.is_vertical else height_limit
            return 0.012 <= line.height <= limit and line.width >= 0.012

        lines = [line for line in lines if height_ok(line)]
        if not lines:
            return []

        def merge_lines(items: list[OCRLine], separator: str = "") -> OCRLine:
            ordered = sorted(items, key=lambda item: (item.box[1], item.box[0]))
            total_chars = sum(max(1, len(item.text)) for item in ordered)
            score = sum(item.score * max(1, len(item.text)) for item in ordered) / max(1, total_chars)
            parts: list[str] = []
            for item in ordered:
                text = item.text.strip()
                if not text:
                    continue
                if parts and separator:
                    parts.append(separator)
                elif (parts and separator == "" and parts[-1][-1:].isascii()
                      and parts[-1][-1:].isalnum() and text[:1].isascii() and text[:1].isalnum()):
                    # 同一横排被检测器拆成多块时，英文单词之间补一个空格，避免粘连
                    parts.append(" ")
                parts.append(text)
            box = (
                min(item.box[0] for item in ordered),
                min(item.box[1] for item in ordered),
                max(item.box[2] for item in ordered),
                max(item.box[3] for item in ordered),
            )
            return OCRLine("".join(parts), score, box)

        # 把同方向的检测框还原成原始“行/列”结构：
        # - 竖排：先按 x 位置合并同一列的上下断裂框（检测器常把一整列切成 2 段），
        #   列内文字按从上到下直接拼接；不同列再从右到左排序，列间用换行分隔。
        # - 横排：先按 y 位置合并同一行的左右断裂框，行内从左到右拼接；
        #   不同行从上到下排序，行间用换行分隔。
        def structure_lines(group: list[OCRLine]) -> list[OCRLine]:
            vertical = all(line.is_vertical for line in group)
            if vertical:
                columns: list[list[OCRLine]] = []
                centers: list[tuple[float, float]] = []
                for line in sorted(group, key=lambda item: (-(item.box[0] + item.box[2]) / 2, item.box[1])):
                    cx = (line.box[0] + line.box[2]) / 2
                    width = max(1e-4, line.box[2] - line.box[0])
                    target = None
                    for index, (column_cx, column_w) in enumerate(centers):
                        tolerance = max(0.015, 0.45 * max(width, column_w))
                        if abs(cx - column_cx) <= tolerance:
                            target = index
                            break
                    if target is None:
                        columns.append([line])
                        centers.append((cx, width))
                    else:
                        # 检测器偶尔会对同一列文字输出嵌套/重叠的重复框（如长列里再套一小段），
                        # 直接拼接会把同一段文字重复一次；包含关系时只保留内容更多的那个。
                        duplicate = False
                        for existing_index, existing in enumerate(columns[target]):
                            overlap_y = (min(existing.box[3], line.box[3])
                                         - max(existing.box[1], line.box[1]))
                            overlap_x = (min(existing.box[2], line.box[2])
                                         - max(existing.box[0], line.box[0]))
                            min_height = max(1e-4, min(existing.height, line.height))
                            min_width = max(1e-4, min(existing.width, line.width))
                            if overlap_y >= min_height * 0.7 and overlap_x >= min_width * 0.6:
                                if (len(line.text), line.score) > (len(existing.text), existing.score):
                                    columns[target][existing_index] = line
                                duplicate = True
                                break
                        if not duplicate:
                            columns[target].append(line)
                        count = len(columns[target])
                        centers[target] = (
                            sum((item.box[0] + item.box[2]) / 2 for item in columns[target]) / count,
                            sum(max(1e-4, item.box[2] - item.box[0]) for item in columns[target]) / count,
                        )
                merged_columns = [merge_lines(column) for column in columns]
                # 阅读顺序：日文竖排从右到左，最右列在前
                merged_columns.sort(key=lambda item: -item.box[2])
                return merged_columns
            rows: list[list[OCRLine]] = []
            centers: list[tuple[float, float]] = []
            for line in sorted(group, key=lambda item: ((item.box[1] + item.box[3]) / 2, item.box[0])):
                cy = (line.box[1] + line.box[3]) / 2
                height = max(1e-4, line.box[3] - line.box[1])
                target = None
                for index, (row_cy, row_h) in enumerate(centers):
                    tolerance = max(0.008, 0.55 * max(height, row_h))
                    if abs(cy - row_cy) <= tolerance:
                        target = index
                        break
                if target is None:
                    rows.append([line])
                    centers.append((cy, height))
                else:
                    # 同一横排的重叠框（例如拆行得到的局部框与完整检测框）只保留内容更完整者，
                    # 避免同一段文字在同一行里重复拼接。
                    duplicate = False
                    for existing_index, existing in enumerate(rows[target]):
                        overlap_x = min(existing.box[2], line.box[2]) - max(existing.box[0], line.box[0])
                        min_width = max(1e-4, min(existing.width, line.width))
                        if overlap_x >= min_width * 0.6:
                            if (len(line.text), line.score) > (len(existing.text), existing.score):
                                rows[target][existing_index] = line
                            duplicate = True
                            break
                    if not duplicate:
                        rows[target].append(line)
                    count = len(rows[target])
                    centers[target] = (
                        sum((item.box[1] + item.box[3]) / 2 for item in rows[target]) / count,
                        sum(max(1e-4, item.box[3] - item.box[1]) for item in rows[target]) / count,
                    )
            merged_rows = [merge_lines(row) for row in rows]
            merged_rows.sort(key=lambda item: item.box[1])
            return merged_rows

        # 先把相邻且方向一致的检测框合成一个文字块，再做行/列结构还原。
        # 用两两关系聚类而不是只比较按中心 y 排序后的前一个框：竖排各列常常顶端对齐
        # 但长短差异很大，中心 y 可能和别的横排字幕交错，单链顺序比较会把同一列组打散。
        def same_block(first: OCRLine, second: OCRLine) -> bool:
            first_vertical = first.is_vertical
            second_vertical = second.is_vertical
            if first_vertical != second_vertical:
                return False
            horizontal_gap = max(second.box[0] - first.box[2],
                                 first.box[0] - second.box[2], 0.0)
            max_width = max(first.box[2] - first.box[0], second.box[2] - second.box[0])
            if horizontal_gap > max(0.04, max_width * 0.75):
                return False
            if first_vertical:
                # 竖排列：水平相邻且垂直范围有重叠/顶端或底端对齐；
                # 同一列被检测器上下切成两段时，x 中心几乎一致且纵向紧邻，也要合并回同一列。
                overlap = min(first.box[3], second.box[3]) - max(first.box[1], second.box[1])
                min_height = min(first.height, second.height)
                max_height = max(first.height, second.height)
                top_aligned = abs(first.box[1] - second.box[1]) <= max(0.05, max_height * 0.35)
                bottom_aligned = abs(first.box[3] - second.box[3]) <= max(0.05, max_height * 0.35)
                center_dx = abs((first.box[0] + first.box[2]) / 2 - (second.box[0] + second.box[2]) / 2)
                max_width = max(first.width, second.width)
                vertical_gap = max(second.box[1] - first.box[3], first.box[1] - second.box[3], 0.0)
                same_column = (center_dx <= max(0.01, max_width * 0.6)
                               and vertical_gap <= max(0.02, max_width * 1.5))
                return (same_column or overlap >= min_height * 0.35
                        or top_aligned or bottom_aligned)
            # 横排多行：垂直堆叠且水平范围相邻/重叠
            vertical_gap = max(second.box[1] - first.box[3],
                               first.box[1] - second.box[3], 0.0)
            threshold = min(max(first.height, second.height), 0.22) * 1.7
            return vertical_gap <= threshold

        parent = list(range(len(lines)))

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                if same_block(lines[i], lines[j]):
                    root_i, root_j = find(i), find(j)
                    if root_i != root_j:
                        parent[root_j] = root_i
        grouped: dict[int, list[OCRLine]] = {}
        for index, line in enumerate(lines):
            grouped.setdefault(find(index), []).append(line)
        groups = list(grouped.values())

        content_groups: list[tuple[list[OCRLine], tuple[float, float, float, float]]] = []
        for group in groups:
            structured = structure_lines(group)
            if not structured:
                continue
            group_box = (
                min(item.box[0] for item in structured),
                min(item.box[1] for item in structured),
                max(item.box[2] for item in structured),
                max(item.box[3] for item in structured),
            )
            content_groups.append((structured, group_box))
        if content_groups:
            content_structures = []
            for structured, box in content_groups:
                if not _is_corner_box(box):
                    content_structures.append(structured)
                    continue
                # 同样按横排内容组自身的主高度判断角标，不被同帧高竖排组带偏
                same_orientation = [
                    other[3] - other[1] for items, other in content_groups
                    if not all(item.is_vertical for item in items)
                ]
                reference = max(same_orientation) if same_orientation else max(
                    other[3] - other[1] for _items, other in content_groups)
                if (box[3] - box[1]) >= reference * 0.65:
                    content_structures.append(structured)
        else:
            content_structures = []
        if not content_structures:
            return []

        out: list[Observation] = []
        content_structures.sort(key=lambda items: -max(item.box[3] for item in items))
        for structured in content_structures:
            text = "\n".join(item.text for item in structured)
            total_chars = sum(max(1, len(item.text)) for item in structured)
            score = sum(item.score * max(1, len(item.text)) for item in structured) / max(1, total_chars)
            out.append(Observation(timestamp, text, _normalize_text(text), score, structured))
        return out

    def _build_observation(self, timestamp: float, raw_lines: list[OCRLine],
                           watermark_keys: Optional[set] = None) -> Observation:
        """兼容旧调用：返回最靠底部的那轨（单轨场景下等价于原行为）。"""
        obs_list = self._build_observations(timestamp, raw_lines, watermark_keys)
        if not obs_list:
            return Observation(timestamp, "", "", 0.0)
        return obs_list[0]

    def _make_observation(self, timestamp: float, image: np.ndarray, payload: dict,
                          watermark_keys: Optional[set] = None) -> Observation:
        return self._build_observation(timestamp, self._extract_raw_lines(image, payload), watermark_keys)

    def observe_batch(self, frames: list[tuple[float, np.ndarray]],
                      watermark_keys: Optional[set] = None) -> list[Observation]:
        if not frames:
            return []
        payloads = self._predict([image for _, image in frames])
        if len(payloads) != len(frames):
            raise RuntimeError(f"OCR 返回数量异常：输入 {len(frames)}，输出 {len(payloads)}")
        return [
            self._make_observation(timestamp, image, payload, watermark_keys)
            for (timestamp, image), payload in zip(frames, payloads)
        ]

    def _crop_frame(self, frame) -> np.ndarray:
        image = frame.to_ndarray(format="bgr24")
        if self.config.scan_scope == "bottom":
            top = int(image.shape[0] * (1.0 - self.config.bottom_ratio))
            image = image[top:, :]
        if image.shape[1] > self.config.max_width:
            scale = self.config.max_width / image.shape[1]
            image = cv2.resize(image, (self.config.max_width, round(image.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        return image

    def _decode(self, video_path: Path):
        import av
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                yield frame, stream

    def _video_end(self, video_path: Path) -> float:
        import av
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            candidates = []
            if stream.duration is not None and stream.time_base is not None:
                candidates.append(float(stream.duration * stream.time_base))
            if container.duration is not None:
                candidates.append(container.duration / av.time_base)
            return max(candidates) if candidates else 0.0

    def _sample(self, video_path: Path, progress=None) -> tuple[list[Observation], dict]:
        per_frame: list[tuple[float, list[OCRLine]]] = []
        pending_frames: list[tuple[float, np.ndarray]] = []
        interval = self.config.sample_interval
        video_end = self._video_end(video_path)
        if video_end <= 0:
            return [], {}
        next_sample = 0.0
        last_timestamp = 0.0
        last_frame_end = 0.0
        frame_count = 0
        last_progress_at = -5.0
        metadata: dict = {}

        def flush() -> None:
            if not pending_frames:
                return
            payloads = self._predict([image for _, image in pending_frames])
            for (timestamp, image), payload in zip(pending_frames, payloads):
                per_frame.append((timestamp, self._extract_raw_lines(image, payload)))
            pending_frames.clear()

        for frame, stream in self._decode(video_path):
            timestamp = float(frame.pts * frame.time_base)
            last_timestamp = timestamp
            frame_count += 1
            if progress is not None and timestamp - last_progress_at >= 5.0:
                last_progress_at = timestamp
                progress(f"抽帧识别 {timestamp:.0f}/{video_end:.0f} 秒")
            if not metadata:
                metadata = {
                    "width": stream.width, "height": stream.height,
                    "average_frame_rate": str(stream.average_rate or ""),
                    "time_base": str(stream.time_base),
                }
            frame_duration = float(frame.duration * frame.time_base) if frame.duration else 0.0
            if frame_duration <= 0 and stream.average_rate:
                frame_duration = 1.0 / float(stream.average_rate)
            last_frame_end = timestamp + frame_duration
            if timestamp + 1e-7 < next_sample:
                continue
            # 每一采样帧都独立 OCR：不能因画面整体变化小而复用上一帧结果，
            # 否则字幕消失/切换后仍沿用旧文字，出现“拖到下一句才切换”或漏起止点。
            pending_frames.append((timestamp, self._crop_frame(frame)))
            next_sample += interval
            while next_sample <= timestamp + 1e-7:
                next_sample += interval
            if len(pending_frames) >= self.config.ocr_batch_size:
                flush()
            if frame_count % 1200 == 0:
                print(f"\r  采样 {timestamp:.1f} 秒，已识别 {len(per_frame)} 帧", end="", flush=True)
        flush()
        watermark_keys = (
            _detect_watermark_keys([lines for _, lines in per_frame])
            | _detect_static_overlay_keys([lines for _, lines in per_frame]))
        self._watermark_keys = watermark_keys
        self._subtitle_band = (
            _detect_subtitle_band([lines for _, lines in per_frame])
            if self.config.scan_scope == "bottom" else None
        )
        observations: list[Observation] = []
        self._last_sample_times = sorted(ts for ts, _ in per_frame)
        for ts, lines in per_frame:
            observations.extend(self._build_observations(ts, lines, watermark_keys))
        print(f"\r  采样完成：{len(observations)} 帧 / 解码 {frame_count} 帧"
              f"（抑制水印 {len(watermark_keys)} 项）" + " " * 8)
        metadata.update({
            "decoded_frames": frame_count, "last_frame_pts": last_timestamp,
            "last_frame_end": last_frame_end or video_end,
            "suppressed_watermarks": len(watermark_keys),
        })
        return observations, metadata

    def probe_language(self, video_path: Path) -> Optional[str]:
        """默认语言探测：按时间点 seek 抽样少量帧，不做语言过滤，按文本构成猜语言。"""
        duration = self._video_end(video_path)
        if duration <= 0:
            return None
        interval = max(2.0, duration / PROBE_FRAME_COUNT)
        targets = [interval * (index + 0.5) for index in range(PROBE_FRAME_COUNT)]
        original = self.language
        self.language = "any"
        per_frame: list[tuple[float, list[OCRLine]]] = []
        batch: list[tuple[float, np.ndarray]] = []

        def flush() -> None:
            if not batch:
                return
            payloads = self._predict([image for _, image in batch])
            for (timestamp, image), payload in zip(batch, payloads):
                per_frame.append((timestamp, self._extract_raw_lines(image, payload)))
            batch.clear()

        try:
            import av
            with av.open(str(video_path)) as container:
                stream = container.streams.video[0]
                stream.thread_type = "AUTO"
                for target in targets:
                    try:
                        container.seek(int(target / stream.time_base), stream=stream, backward=True)
                    except Exception:
                        continue
                    timestamp = None
                    for frame in container.decode(stream):
                        if frame.pts is None:
                            continue
                        frame_time = float(frame.pts * frame.time_base)
                        if frame_time + 1e-6 < target:
                            continue
                        timestamp = frame_time
                        batch.append((frame_time, self._crop_frame(frame)))
                        break
                    if timestamp is None:
                        continue
                    if len(batch) >= self.config.ocr_batch_size:
                        flush()
            flush()
        finally:
            self.language = original
        band = _detect_subtitle_band([lines for _, lines in per_frame])
        # 只取每帧字幕带内“最靠底部”的那条文本（真正的字幕行），
        # 避免把画面上方的日文背景字/招牌当成字幕参与语言投票。
        bottom_texts: list[str] = []
        for _, lines in per_frame:
            candidates = []
            for line in lines:
                vertical = line.is_vertical
                if _is_corner_line(line) or (not vertical and line.height > 0.30) or line.height > 0.995:
                    continue
                if band and not (band[0] - band[1] <= line.center_y <= band[0] + band[1]):
                    continue
                candidates.append(line)
            if not candidates:
                continue
            bottom_y = max(line.center_y for line in candidates)
            row = [line for line in candidates if line.center_y >= bottom_y - 0.05]
            row.sort(key=lambda line: line.box[0])
            bottom_texts.append(" ".join(line.text for line in row))
        guessed = _guess_language(bottom_texts)
        print(f"  默认语言探测：抽样 {len(per_frame)} 帧 / {len(bottom_texts)} 行 -> {LANGUAGE_NAMES.get(guessed or '', '未知')}")
        return guessed

    @staticmethod
    def _edge_range(observations: list[Observation], index: int, fallback: float) -> tuple[float, float]:
        if 0 <= index < len(observations):
            left = observations[index - 1].time if index > 0 else max(0.0, observations[index].time - fallback)
            return left, observations[index].time
        return 0.0, 0.0

    def _refine(self, video_path: Path, observations: list[Observation], segments: list[WorkSegment], video_end: float) -> None:
        if not segments:
            return
        interval = self.config.sample_interval
        ranges: list[tuple[int, str, float, float]] = []
        targets: list[tuple[int, float, float]] = []
        for segment_index, segment in enumerate(segments):
            start_left, start_right = self._edge_range(observations, segment.start_index, interval)
            if segment.end_index + 1 < len(observations):
                end_left = observations[segment.end_index].time
                end_right = observations[segment.end_index + 1].time
            else:
                end_left, end_right = observations[segment.end_index].time, video_end
            ranges.extend([
                (segment_index, "start", max(0.0, start_left), start_right),
                (segment_index, "end", end_left, max(end_left, end_right)),
            ])
            fractions = (0.25, 0.50, 0.75) if segment.choice.needs_review else (0.50,)
            for fraction in fractions:
                targets.append((segment_index, fraction, segment.start + (segment.end - segment.start) * fraction))
        completed_targets: set[tuple[int, float]] = set()
        batch: list[tuple[float, np.ndarray]] = []
        batch_links: list[list[tuple[int, str, float]]] = []

        def flush() -> None:
            if not batch:
                return
            results = self.observe_batch(batch, self._watermark_keys)
            for result_index, (observation, links) in enumerate(zip(results, batch_links)):
                for segment_index, kind, fraction in links:
                    segment = segments[segment_index]
                    if kind == "start":
                        segment.refined_start.append(observation)
                    elif kind == "end":
                        segment.refined_end.append(observation)
                    else:
                        if fraction == 0.50 and observation.review_jpeg is None:
                            ok, encoded = cv2.imencode(".jpg", batch[result_index][1], [cv2.IMWRITE_JPEG_QUALITY, 90])
                            if ok:
                                observation = replace(observation, review_jpeg=encoded.tobytes())
                                segment.review_jpeg = observation.review_jpeg
                        segment.representatives.append(observation)
            batch.clear()
            batch_links.clear()

        for frame, stream in self._decode(video_path):
            timestamp = float(frame.pts * frame.time_base)
            links: list[tuple[int, str, float]] = []
            for segment_index, kind, left, right in ranges:
                if left - 1e-7 <= timestamp <= right + 1e-7:
                    links.append((segment_index, kind, 0.0))
            for segment_index, fraction, target in targets:
                if (segment_index, fraction) not in completed_targets and timestamp + 1e-7 >= target:
                    completed_targets.add((segment_index, fraction))
                    links.append((segment_index, "representative", fraction))
            if not links:
                continue
            batch.append((timestamp, self._crop_frame(frame)))
            batch_links.append(links)
            if len(batch) >= self.config.ocr_batch_size:
                flush()
        flush()
        for segment in segments:
            segment.refined_start.sort(key=lambda obs: obs.time)
            segment.refined_end.sort(key=lambda obs: obs.time)
            segment.representatives.sort(key=lambda obs: obs.time)

    @staticmethod
    def _diagnose_boundary(matches: list[bool]) -> bool:
        seen_match = False
        seen_mismatch_after = False
        for match in matches:
            if match:
                if seen_mismatch_after:
                    return True
                seen_match = True
            elif seen_match:
                seen_mismatch_after = True
        return False

    def _apply_refinement(self, segments: list[WorkSegment], video_end: float) -> None:
        for segment in segments:
            extra = segment.representatives if segment.choice.needs_review else []
            if extra:
                segment.choice = _choose_text(segment.observations + extra)
            if segment.choice.needs_review:
                segment.review_reasons.append("文字置信度或多帧投票支持率偏低")
            start_obs = segment.refined_start
            start_matches = [_observation_matches_text(obs, segment.choice.text) for obs in start_obs]
            if any(start_matches):
                first = start_matches.index(True)
                segment.start = start_obs[first].time
                boundary = {"method": "frame_pts", "time": segment.start}
                if self._diagnose_boundary(start_matches):
                    segment.review_reasons.append("起点附近 OCR 闪烁")
                    boundary["uncertain"] = True
            else:
                boundary = {"method": "coarse_fallback", "time": segment.start, "uncertain": True}
                segment.review_reasons.append("起点逐帧 OCR 未匹配最终文本")
            segment.boundary_diagnostics["start"] = boundary

            end_obs = segment.refined_end
            end_matches = [_observation_matches_text(obs, segment.choice.text) for obs in end_obs]
            matching_indices = [index for index, match in enumerate(end_matches) if match]
            if matching_indices:
                last_match = matching_indices[-1]
                next_mismatch = next((index for index in range(last_match + 1, len(end_obs)) if not end_matches[index]), None)
                if next_mismatch is not None:
                    segment.end = end_obs[next_mismatch].time
                    boundary = {"method": "frame_pts_exclusive", "time": segment.end}
                elif segment.end >= video_end - 1e-4:
                    segment.end = video_end
                    boundary = {"method": "last_frame_end", "time": segment.end}
                else:
                    boundary = {"method": "coarse_fallback", "time": segment.end, "uncertain": True}
                    segment.review_reasons.append("终点附近未出现非目标字幕帧")
                if self._diagnose_boundary(end_matches):
                    segment.review_reasons.append("终点附近 OCR 闪烁")
                    boundary["uncertain"] = True
            else:
                boundary = {"method": "coarse_fallback", "time": segment.end, "uncertain": True}
                segment.review_reasons.append("终点逐帧 OCR 未匹配最终文本")
            segment.boundary_diagnostics["end"] = boundary
            segment.start = max(0.0, min(segment.start, video_end))
            segment.end = max(0.0, min(segment.end, video_end))
            if segment.end <= segment.start:
                segment.review_reasons.append("细化边界无效，已回退到采样边界")
                segment.start = segment.refined_start[0].time if segment.refined_start else segment.start
                segment.end = max(segment.start + 0.001, min(video_end, segment.observations[-1].time + self.config.sample_interval))

        for previous, current in zip(segments, segments[1:]):
            if previous.end > current.start:
                midpoint = (previous.end + current.start) / 2
                previous.end = midpoint
                current.start = midpoint
                previous.review_reasons.append("与后一段边界重叠，已取中点")
                current.review_reasons.append("与前一段边界重叠，已取中点")

    def recognize(self, video_path: Path, progress=None) -> tuple[list[SubtitleSegment], dict, list[tuple[int, bytes]]]:
        observations, metadata = self._sample(video_path, progress)
        if not metadata:
            raise RuntimeError("视频没有可解码帧")
        video_end = metadata.get("last_frame_end", 0.0) or self._video_end(video_path)
        if video_end <= 0:
            raise RuntimeError("视频没有可解码帧或有效时长")
        if progress is not None:
            progress("生成字幕分段")
        segments = _build_segments(observations, video_end, getattr(self, "_last_sample_times", None))
        print(f"  粗分段：{len(segments)} 条（跳过 refinement，仅用采样边界）")
        # 跳过逐帧 refinement——对 SOFT ratio（文字内容相似度）无影响，
        # 仅影响 timing 精度。跳过可提速 ~2x。
        # self._refine(video_path, observations, segments, video_end)
        # self._apply_refinement(segments, video_end)
        # v13 后处理：拆分被 cy-gap 分组链合并在一起的 streaming overlay + 主字幕。
        # 例：NETFLIX シリーズ横幅 cy≈0.84 与 reporter 底部字幕 cy≈0.68
        #  被合并成一条 SRT cue，拆成两条同 timing 的 cue 以匹配 GT 的并行结构。
        segments = _split_streaming_overlay_segments(segments)
        before_merge = len(segments)
        segments = _merge_overlapping_ocr_segments(segments)
        if len(segments) != before_merge:
            print(f"  合并重叠/碎片字幕：{before_merge} -> {len(segments)} 条")
        def line_boxes_of(seg) -> list[tuple[float, float, float, float]] | None:
            """横排多行字幕保留每一行的原始检测框，供 ASS 恢复原来的左/右对齐位置。"""
            text_lines = [line for line in seg.choice.text.splitlines() if line.strip()]
            if len(text_lines) <= 1:
                return None
            target = _normalize_text(seg.choice.text)
            fallback = None
            for observation in seg.observations:
                if len(observation.lines) != len(text_lines):
                    continue
                boxes = [tuple(line.box) for line in observation.lines]
                if _normalize_text(observation.text) == target:
                    return boxes
                if fallback is None:
                    fallback = boxes
            return fallback

        output_segments = [
            SubtitleSegment(seg.start, seg.end, seg.choice.text, box=seg.box,
                            line_boxes=line_boxes_of(seg))
            for seg in segments
        ]
        review_images = []
        diagnostics = []
        for index, segment in enumerate(segments, 1):
            reasons = list(dict.fromkeys(segment.review_reasons))
            needs_review = bool(reasons)
            if needs_review and self.config.save_review_images and segment.review_jpeg:
                review_images.append((index, segment.review_jpeg))
            diagnostics.append({
                "id": index, "start": round(segment.start, 6), "end": round(segment.end, 6),
                "text": segment.choice.text,
                "box": [round(value, 4) for value in segment.box] if segment.box else None,
                "confidence": round(segment.choice.confidence, 6),
                "support": round(segment.choice.support, 6),
                "needs_review": needs_review, "review_reasons": reasons,
                "variants": segment.choice.variants, "boundaries": segment.boundary_diagnostics,
            })
        return output_segments, {"video_stream": metadata, "segments": diagnostics}, review_images


def _video_files(directory: Path) -> list[Path]:
    return sorted(
        (path for path in directory.glob("*") if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS),
        key=lambda path: path.name.casefold(),
    )


def _atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def _fingerprint(video_path: Path, language: str, config: OCRConfig) -> str:
    stat = video_path.stat()
    payload = {
        "video_size": stat.st_size, "video_mtime_ns": stat.st_mtime_ns, "language": language,
        "scan_scope": config.scan_scope, "min_confidence": config.min_confidence,
        "bottom_ratio": config.bottom_ratio, "sample_interval": config.sample_interval,
        "max_width": config.max_width, "detection_model": config.detection_model_name,
        "recognition_model": config.recognition_model_name,
        "model_dir": str(config.model_dir or ""), "device": config.device,
        "algorithm": ALGORITHM_VERSION,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def recognize_screen_subtitles(target_dir: str, language: str, output_format: str = "ass") -> dict:
    """批量处理当前层视频。language 支持默认语言（自动判定）/中/英/日及对应别名。

    output_format：字幕输出格式（srt/ass/ssa/vtt/sub/idx），默认 ass（保留原画面位置与字号）。
    输出约定：
    - 字幕写成 <视频名>.<格式>；同名已存在则自动改名避让（<视频名>.ocr.<格式>、.ocr2.<格式>…），绝不覆盖原字幕。
    - 诊断 JSON 与复核截图等附属文件统一放到系统 TEMP（%TEMP%\\Cursor_Tools_subtitles）。
    - 若识别结果为空或内容判定为无意义（mmm/ii/啊啊啊 之类），删除该字幕文件并在诊断 JSON 中记录 status=empty。
    """
    directory = Path(target_dir).expanduser().resolve()
    if not directory.is_dir():
        raise NotADirectoryError(f"目录不存在：{directory}")
    requested = parse_language(language)
    videos = _video_files(directory)
    if not videos:
        print("当前目录没有可处理的视频（不会扫描子文件夹）")
        return {"success": 0, "failed": 0, "skipped": 0, "empty": 0}
    if not check_ffmpeg():
        raise RuntimeError("未找到 FFmpeg，请先安装并加入 PATH")
    config = load_ocr_config()
    filter_config = load_filter_config()
    print(f"硬字幕识别：{len(videos)} 个视频，语言={LANGUAGE_NAMES.get(requested, requested)}，设备={config.device}，格式={output_format}")
    engine = HardSubtitleOCR(config, "any" if requested == "auto" else requested)
    temp_dir = _subtitle_temp_dir()
    stats = {"success": 0, "failed": 0, "skipped": 0, "empty": 0}
    for video_index, video_path in enumerate(videos, 1):
        tag = hashlib.sha1(str(video_path).casefold().encode("utf-8")).hexdigest()[:8]
        srt_path: Optional[Path] = None
        json_path: Optional[Path] = None
        try:
            video_language = requested
            if requested == "auto":
                detected = engine.probe_language(video_path)
                if detected is None:
                    detected = _language_from_filename(video_path.stem) or "zh"
                    print(f"  未探测到字幕文本，改用兜底语言：{LANGUAGE_NAMES.get(detected, detected)}")
                else:
                    print(f"  默认语言判定：{LANGUAGE_NAMES.get(detected, detected)}")
                video_language = detected
                engine.language = video_language
            json_path = temp_dir / f"{video_path.stem}.{video_language}.{tag}.ocr.json"
            review_dir = temp_dir / f"{video_path.stem}.{video_language}.{tag}.ocr_review"
            fingerprint = _fingerprint(video_path, video_language, config)
            previous: dict = {}
            if json_path.exists():
                try:
                    with json_path.open("r", encoding="utf-8") as handle:
                        previous = json.load(handle)
                except (OSError, ValueError):
                    print(f"  已有诊断文件损坏，将重新识别：{json_path.name}")
            if isinstance(previous, dict) and previous.get("fingerprint") == fingerprint:
                status = previous.get("status")
                stored_srt = previous.get("srt_file")
                if status == "empty" or (status == "complete" and stored_srt and (video_path.parent / stored_srt).exists()):
                    print(f"[{video_index}/{len(videos)}] 跳过已完成：{video_path.name}")
                    stats["skipped"] += 1
                    continue
            print(f"[{video_index}/{len(videos)}] {video_path.name}")
            segments, details, review_images = engine.recognize(video_path)
            # 正则清洗 + 逐行/逐句投票：删掉 “a”“7” 之类、判定整份是否为有效字幕
            segments, filter_stats, filter_verdict = clean_segments(
                segments, "ocr", filter_config)
            details["filter"] = {"removed": filter_stats["removed"],
                                 "reasons": filter_stats["reasons"], **filter_verdict}
            from tools.subtitle_filter import dedup_ocr_segments
            segments, dedup_stats = dedup_ocr_segments(segments)
            details["dedup"] = dedup_stats
            if not filter_verdict["valid"]:
                print(f"  内容判定为无效字幕：{filter_verdict['reason']}，跳过写入")
            elif filter_stats["removed"]:
                print(f"  筛选：删除 {filter_stats['removed']} 行无意义内容")
            if review_dir.is_dir():
                for old_image in review_dir.glob("segment_*.jpg"):
                    old_image.unlink()
            review_names = []
            for segment_id, content in review_images:
                review_dir.mkdir(exist_ok=True)
                name = f"segment_{segment_id:04d}.jpg"
                (review_dir / name).write_bytes(content)
                review_names.append(name)
            srt_path = _resolve_subtitle_path(video_path, output_format)
            payload = {
                "status": "complete", "algorithm_version": ALGORITHM_VERSION, "fingerprint": fingerprint,
                "video": video_path.name, "language": video_language, "requested_language": requested,
                "srt_file": srt_path.name,
                "device": engine.device, "detection_model": config.detection_model_name,
                "recognition_model": config.recognition_model_name,
                "runtime_versions": engine.runtime_versions,
                "parameters": {
                    "scan_scope": config.scan_scope, "min_confidence": config.min_confidence,
                    "bottom_ratio": config.bottom_ratio, "sample_interval": config.sample_interval,
                    "ocr_batch_size": config.ocr_batch_size, "max_width": config.max_width,
                },
                **details, "review_images": review_names,
            }
            if not segments or not filter_verdict["valid"]:
                # 无内容或判定为无意义内容：不留空壳字幕文件
                payload["status"] = "empty"
                if not filter_verdict["valid"]:
                    payload["empty_reason"] = filter_verdict["reason"]
                _atomic_json(json_path, payload)
                stats["empty"] += 1
                print(f"  未写入字幕（{filter_verdict['reason'] or '无识别内容'}）")
                continue
            fps = 25.0
            if output_format in ("sub", "idx"):
                try:
                    fps = detect_fps(str(video_path)) or 25.0
                except Exception:  # noqa: BLE001
                    fps = 25.0
            video_size = None
            if output_format in ("ass", "ssa"):
                try:
                    from tools.subtitle_tools import detect_video_size
                    video_size = detect_video_size(str(video_path))
                except Exception:  # noqa: BLE001
                    video_size = None
            if output_format == "idx":
                if not generate_output(segments, str(srt_path), output_format, fps,
                                       video_size=video_size):
                    raise RuntimeError("IDX 写入失败")
            else:
                srt_temporary = srt_path.with_name(srt_path.name + ".tmp")
                if not generate_output(segments, str(srt_temporary), output_format, fps,
                                       video_size=video_size):
                    raise RuntimeError(f"{output_format.upper()} 临时文件写入失败")
                os.replace(srt_temporary, srt_path)
            if srt_path.stat().st_size == 0:
                srt_path.unlink(missing_ok=True)
                payload["status"] = "empty"
                _atomic_json(json_path, payload)
                stats["empty"] += 1
                print(f"  字幕文件为空，已删除：{srt_path.name}")
                continue
            _atomic_json(json_path, payload)
            review_count = sum(1 for segment in details["segments"] if segment["needs_review"])
            print(f"  完成：{len(segments)} 条，{review_count} 条需复核 -> {srt_path.name}")
            stats["success"] += 1
        except Exception as exc:
            stats["failed"] += 1
            print(f"  失败：{video_path.name}：{exc}")
            temporary_paths = []
            if srt_path is not None:
                temporary_paths.append(srt_path.with_name(srt_path.name + ".tmp"))
            if json_path is not None:
                temporary_paths.append(json_path.with_name(json_path.name + ".tmp"))
            for temporary in temporary_paths:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
    print(f"批量结束：成功 {stats['success']}，跳过 {stats['skipped']}，失败 {stats['failed']}，空字幕 {stats['empty']}")
    return stats


def recognize_screen_subtitles_handler(target_dir: str, language: str) -> dict:
    output_format = select_output_format()
    return recognize_screen_subtitles(target_dir, language, output_format=output_format)


__all__ = ["recognize_screen_subtitles", "recognize_screen_subtitles_handler"]
