"""字幕内容筛选：正则清洗 + 逐行/逐句投票判定。

判定策略（不依赖下载的小模型，理由见下）：
    1. 逐行清洗：按正则删除单字符字母数字、纯数字/符号行；语音识别还可把
       单字符重复行（如 “啊啊啊”“mmm”）改写为 “啊——”。
    2. 逐行投票：用字符多样性、最长同字符连写、拉丁字母元音缺失等特征打分，
       低于阈值记为“无效行”。
    3. 逐句投票：按句末标点切句，同样打分。
    4. 整文件判定：单个视频字幕通常只有几行，所以只在“行数较多且多数无效”
       或“全部行都无效”时才整体判为无效，避免误删正常短视频字幕。

为什么不用小模型：
    · 本任务要识别的是机械噪声（mmm / ii / 啊啊啊），规则判定可解释、可复现，
      且能通过 config.ini 直接调参；
    · 决策小模型需要额外几百 MB 权重与推理运行时，会让便携包更大、整批明显变慢，
      而它对这种“重复字符噪声”的判断并不比规则更准。
"""
from __future__ import annotations

import configparser
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

# 默认正则：单个字母或数字（如 “我” 之外的 “a”“7”），整行只有这一个字符时删除
SINGLE_ALNUM = re.compile(r"^[A-Za-z0-9]$")
# 单字符重复整行：^(.)\1*$
REPEAT_CHAR = re.compile(r"^(.)\1*$")
SENTENCE_SPLIT = re.compile(r"[。！？!?；;…]+")
GARBAGE_TOKEN = re.compile(r"(?i)^(?:m+|h+m+|u+h+|a+h+|e+h+|i+i*|o+h+|h+u+h+)$")


@dataclass
class FilterConfig:
    enabled: bool = True
    drop_single_alnum: bool = True
    drop_no_letter: bool = True
    repeat_char_rewrite: bool = True       # 仅语音识别生效（画面识别按用户要求不改写）
    repeat_char_replacement: str = "\\1——"
    min_line_score: float = 0.45
    min_valid_ratio: float = 0.35
    min_lines_for_ratio: int = 8
    # 整份内容高度重复（同一句反复出现）时判无效：OCR 把海报/水印当成字幕、
    # ASR 把同一句呻吟识别几十次都属于这类，单看每行分数分辨不出来
    max_top_ratio: float = 0.30
    min_lines_for_repeat: int = 10
    extra_drop_patterns: list[re.Pattern] = field(default_factory=list)


def _as_bool(value: str, default: bool) -> bool:
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on", "是", "开"):
        return True
    if text in ("0", "false", "no", "off", "否", "关"):
        return False
    return default


def default_config_path() -> Path | None:
    """按“当前工作目录 → 项目根目录”顺序找 config.ini。"""
    for base in (Path.cwd(), Path(__file__).resolve().parent.parent):
        candidate = base / "config.ini"
        if candidate.is_file():
            return candidate
    return None


def load_filter_config(ini_path: str | Path | None = None) -> FilterConfig:
    """从 config.ini 的 [subtitle_filter] 读取配置，缺失时用默认值。"""
    config = FilterConfig()
    path = Path(ini_path) if ini_path else default_config_path()
    if not path or not path.is_file():
        return config
    parser = configparser.ConfigParser()
    try:
        parser.read(path, encoding="utf-8")
    except (OSError, configparser.Error):
        return config
    if not parser.has_section("subtitle_filter"):
        return config
    section = parser["subtitle_filter"]
    config.enabled = _as_bool(section.get("enabled", "true"), True)
    config.drop_single_alnum = _as_bool(section.get("drop_single_alnum", "true"), True)
    config.drop_no_letter = _as_bool(section.get("drop_no_letter", "true"), True)
    config.repeat_char_rewrite = _as_bool(section.get("repeat_char_rewrite", "true"), True)
    replacement = section.get("repeat_char_replacement", "").strip()
    if replacement:
        # 允许用户按习惯写 $1——，内部改用反向引用写法
        config.repeat_char_replacement = replacement.replace("$1", "\\1")
    try:
        config.min_line_score = float(section.get("min_line_score", "0.45"))
        config.min_valid_ratio = float(section.get("min_valid_ratio", "0.35"))
        config.min_lines_for_ratio = int(section.get("min_lines_for_ratio", "8"))
        config.max_top_ratio = float(section.get("max_top_ratio", "0.30"))
        config.min_lines_for_repeat = int(section.get("min_lines_for_repeat", "10"))
    except ValueError:
        pass
    for raw in section.get("extra_drop_patterns", "").split(","):
        raw = raw.strip()
        if not raw:
            continue
        try:
            config.extra_drop_patterns.append(re.compile(raw))
        except re.error:
            print(f"[字幕筛选] 忽略无效正则：{raw}")
    return config


def _max_run(text: str) -> int:
    longest = run = 1
    for previous, current in zip(text, text[1:]):
        run = run + 1 if current == previous else 1
        longest = max(longest, run)
    return longest if text else 0


def line_score(text: str) -> float:
    """给单行字幕打 0~1 分，越低越像无意义噪声。"""
    content = text.strip()
    if not content:
        return 0.0
    letters = sum(1 for char in content if char.isalpha())
    if letters == 0:
        return 0.0
    length = len(content)
    diversity = len(set(content)) / length
    run_ratio = _max_run(content) / length
    score = 0.5 * min(1.0, diversity / 0.5) + 0.5 * (1.0 - run_ratio)
    latin = [char for char in content.lower() if "a" <= char <= "z"]
    if latin and len(latin) >= length * 0.6 and not any(vowel in latin for vowel in "aeiouy"):
        score *= 0.35
    # 只有两个拉丁字母（ok / hi / mm）信息量偏低；两个汉字（你好 / 再见）是正常字幕，不降权
    if length <= 2 and len(latin) == length:
        score *= 0.5
    if GARBAGE_TOKEN.match(content):
        score = min(score, 0.15)
    return round(min(1.0, max(0.0, score)), 3)


def split_sentences(texts: Iterable[str]) -> list[str]:
    sentences: list[str] = []
    for text in texts:
        for piece in SENTENCE_SPLIT.split(text):
            piece = piece.strip()
            if piece:
                sentences.append(piece)
    return sentences


def judge_lines(texts: Sequence[str], config: FilterConfig,
                weak_flags: Sequence[bool] | None = None) -> dict:
    """逐行、逐句投票并给出整文件结论。

    weak_flags 标记“改写自纯重复字符”的行：它们保留在字幕里，但不作为有效内容计票，
    这样一整份只有 mmm / ii / 啊啊啊 的字幕仍然会被判为无效。
    """
    scores = [line_score(text) for text in texts]
    if weak_flags:
        scores = [min(score, 0.2) if weak else score
                  for score, weak in zip(scores, weak_flags)]
    valid_flags = [score >= config.min_line_score for score in scores]
    total = len(texts)
    valid_lines = sum(valid_flags)
    sentences = split_sentences(texts)
    sentence_scores = [line_score(sentence) for sentence in sentences]
    valid_sentences = sum(1 for score in sentence_scores if score >= config.min_line_score)
    ratio = valid_lines / total if total else 0.0

    if total == 0:
        valid, reason = False, "没有任何字幕行"
    elif valid_lines == 0:
        valid, reason = False, "全部字幕行都是无意义内容"
    elif total >= config.min_lines_for_ratio and ratio < config.min_valid_ratio:
        valid, reason = False, f"有效行占比过低（{valid_lines}/{total}）"
    else:
        valid, reason = True, ""

    # 重复度判定：同一句占整份字幕的比例过高，视为无效（对正常对话几乎不触发）
    top_text, top_ratio = "", 0.0
    if total >= config.min_lines_for_repeat:
        counter: dict[str, int] = {}
        for text in texts:
            counter[text] = counter.get(text, 0) + 1
        top_text, top_count = max(counter.items(), key=lambda item: item[1])
        top_ratio = top_count / total
        if valid and top_ratio >= config.max_top_ratio:
            valid = False
            reason = f"内容高度重复：{top_text[:20]!r} 占 {top_ratio:.0%}"

    return {
        "valid": valid,
        "reason": reason,
        "top_text": top_text,
        "top_ratio": round(top_ratio, 3),
        "lines": total,
        "valid_lines": valid_lines,
        "line_ratio": round(ratio, 3),
        "sentences": len(sentences),
        "valid_sentences": valid_sentences,
        "weakest_score": min(scores) if scores else 0.0,
        "average_score": round(sum(scores) / total, 3) if total else 0.0,
    }


def clean_segments(segments: Sequence, kind: str, config: FilterConfig) -> tuple[list, dict, dict]:
    """按规则清洗字幕段，返回 (保留段, 统计, 判定)。

    segments 只需有 text 属性（SubtitleSegment 或本项目的字幕段对象）；kind 取 "ocr" / "asr"。
    """
    stats = {"removed": 0, "rewritten": 0, "kept": 0, "reasons": {}}
    verdict = {"valid": True, "reason": "", "lines": len(segments)}

    def note(reason: str) -> None:
        stats["reasons"][reason] = stats["reasons"].get(reason, 0) + 1

    if not config.enabled:
        stats["kept"] = len(segments)
        return list(segments), stats, verdict

    kept: list = []
    weak_flags: list[bool] = []
    for segment in segments:
        text = str(getattr(segment, "text", "") or "").strip()
        if not text:
            stats["removed"] += 1
            note("空行")
            continue
        if config.drop_single_alnum and SINGLE_ALNUM.match(text):
            stats["removed"] += 1
            note("单个字母/数字")
            continue
        if any(pattern.match(text) for pattern in config.extra_drop_patterns):
            stats["removed"] += 1
            note("自定义正则")
            continue
        if config.drop_no_letter and not any(char.isalpha() for char in text):
            stats["removed"] += 1
            note("只有数字或符号")
            continue
        if kind == "asr" and config.repeat_char_rewrite and REPEAT_CHAR.match(text):
            rewritten = REPEAT_CHAR.sub(config.repeat_char_replacement, text)
            if rewritten != text:
                text = rewritten
                stats["rewritten"] += 1
                note("单字符重复改写")
                segment.text = text
                kept.append(segment)
                weak_flags.append(True)
                continue
        segment.text = text
        kept.append(segment)
        weak_flags.append(False)

    stats["kept"] = len(kept)
    verdict = judge_lines([str(getattr(segment, "text", "")) for segment in kept], config, weak_flags)
    return kept, stats, verdict
