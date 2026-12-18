# -*- coding: utf-8 -*-
"""字幕生成回归测试（不依赖显卡与模型权重，可快速运行）。

运行：
    zimu\\runtime_ocr\\python.exe -m unittest discover -s zimu\\tests -v
"""
from __future__ import annotations

import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ZIMU_ROOT = Path(__file__).resolve().parent.parent
if str(ZIMU_ROOT) not in sys.path:
    sys.path.insert(0, str(ZIMU_ROOT))

from tools.hardsub_ocr import (  # noqa: E402
    HardSubtitleOCR, OCRConfig, OCRLine, Observation, _build_segments,
    _detect_static_overlay_keys,
)
from tools.subtitle_tools import SubtitleSegment, generate_ass  # noqa: E402
from worker_asr import trim_cues_to_speech  # noqa: E402


class OcrTimelineTests(unittest.TestCase):
    def test_ocr_subtitle_ends_at_first_blank_sample(self):
        box = (0.30, 0.72, 0.70, 0.80)
        box2 = (0.30, 0.72, 0.70, 0.80)
        observations = [
            Observation(1.2, "Hello world", "helloworld", 0.95, [OCRLine("Hello world", 0.95, box)]),
            Observation(1.5, "Hello world", "helloworld", 0.96, [OCRLine("Hello world", 0.96, box)]),
            Observation(6.0, "Second line", "secondline", 0.94, [OCRLine("Second line", 0.94, box2)]),
            Observation(6.3, "Second line", "secondline", 0.95, [OCRLine("Second line", 0.95, box2)]),
        ]
        sample_times = [round(i * 0.3, 2) for i in range(0, 13)] + [6.0, 6.3, 6.6, 6.9, 7.2]
        segments = _build_segments(observations, 12.0, sample_times)
        self.assertEqual(len(segments), 2)
        self.assertAlmostEqual(segments[0].start, 1.2, places=2)
        self.assertAlmostEqual(segments[0].end, 1.8, places=2)
        self.assertIsNotNone(segments[0].box)
        self.assertAlmostEqual(segments[1].end, 6.6, places=2)

    def test_false_positive_filters(self):
        lines = [[OCRLine("STATION", 0.95, (0.40, 0.05, 0.60, 0.10))] for _ in range(10)]
        keys = _detect_static_overlay_keys(lines)
        self.assertTrue(keys)  # 全程静止文字按固定台标/招牌抑制

        engine = HardSubtitleOCRStub()
        payload = {
            "rec_texts": ["Hello", "....", "LowScore"],
            "rec_scores": [0.95, 0.99, 0.10],
            "rec_boxes": [[10, 10, 100, 40], [10, 50, 100, 80], [10, 90, 100, 120]],
        }
        raw = engine._extract_raw_lines(np.zeros((360, 640, 3), np.uint8), payload)
        self.assertEqual([line.text for line in raw], ["Hello"])
        # 过小文字在组帧阶段被过滤
        observations = engine._build_observations(1.0, [OCRLine("Tiny", 0.95, (0.4, 0.5, 0.5, 0.502))])
        self.assertEqual(observations, [])


class AssLayoutTests(unittest.TestCase):
    def test_ass_position_font_and_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out.ass"
            segments = [SubtitleSegment(1.0, 2.0, "Top {title}\nSecond", box=(0.35, 0.10, 0.65, 0.20))]
            self.assertTrue(generate_ass(segments, str(path)))
            content = path.read_text(encoding="utf-8")
            self.assertIn("[V4+ Styles]", content)
            self.assertIn("Style: Default,Arial", content)
            match = re.search(r"\{\\an5\\pos\((\d+),(\d+)\)\\fs(\d+)\}", content)
            self.assertIsNotNone(match)
            self.assertEqual(int(match.group(1)), 960)
            self.assertEqual(int(match.group(2)), 162)
            self.assertIn(r"\{title\}", content)
            self.assertIn(r"\N", content)

    def test_ass_collision_avoidance(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out.ass"
            box = (0.35, 0.10, 0.65, 0.20)
            segments = [
                SubtitleSegment(1.0, 2.0, "First line", box=box),
                SubtitleSegment(1.0, 2.0, "Second line", box=box),
            ]
            self.assertTrue(generate_ass(segments, str(path)))
            positions = re.findall(r"\\pos\((\d+),(\d+)\)", path.read_text(encoding="utf-8"))
            self.assertEqual(len(positions), 2)
            self.assertEqual(positions[0][0], positions[1][0])
            self.assertNotEqual(positions[0][1], positions[1][1])  # 重叠时第二条被挪开


class AsrSilenceTrimTests(unittest.TestCase):
    def test_trim_stretched_tail_keep_normal_cue(self):
        sample_rate = 16000
        audio = np.zeros(sample_rate * 3, dtype=np.float32)
        t = np.arange(int(sample_rate * 1.0)) / sample_rate
        tone = 0.25 * np.sin(2 * np.pi * 440 * t) * np.hanning(len(t))
        audio[int(sample_rate * 0.5):int(sample_rate * 0.5) + len(tone)] = tone
        # 原字幕故意拖到 3.0s，末尾 1.5s 是静音
        trimmed = trim_cues_to_speech([(0.5, 3.0, "hello")], audio, sample_rate)
        self.assertLess(trimmed[0][1], 2.2)
        self.assertGreater(trimmed[0][1], 1.2)
        # 本来正常的字幕不被改动
        normal = trim_cues_to_speech([(0.5, 1.5, "hello")], audio, sample_rate)
        self.assertEqual(normal[0], (0.5, 1.5, "hello"))


class HardSubtitleOCRStub(HardSubtitleOCR):
    """绕过模型初始化，只测试纯 Python 过滤逻辑。"""

    def __init__(self):
        self.config = OCRConfig(min_confidence=0.38, scan_scope="full")
        self.language = "any"


if __name__ == "__main__":
    unittest.main(verbosity=2)
