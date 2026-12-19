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
    _detect_static_overlay_keys, _is_corner_line,
)
from tools.manga_ocr import MangaOCR, _expand_recognition_quad, _projection_bands  # noqa: E402
from tools.subtitle_tools import (  # noqa: E402
    SubtitleSegment, _horizontal_alignment, generate_ass, generate_output,
)
from tools.subtitle_filter import (  # noqa: E402
    dedup_ocr_segments, polish_text, tidy_asr_cues,
)
from tools.hardsub_ocr import (  # noqa: E402
    HardSubtitleOCR, Observation, TextChoice, WorkSegment,
    _merge_overlapping_ocr_segments, OCRLine,
)
from worker_asr import (  # noqa: E402
    _multichannel_downmix_filter, detect_engine, parakeet_language_supported,
    speech_chunks, split_ctc_text_cues, trim_cues_to_speech,
    whisper_word_timestamps_supported,
)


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
        # 边界取相邻空白采样与首末出现采样的中点，避免整段晚一个采样间隔
        self.assertAlmostEqual(segments[0].start, 1.05, places=2)
        self.assertAlmostEqual(segments[0].end, 1.65, places=2)
        self.assertIsNotNone(segments[0].box)
        self.assertAlmostEqual(segments[1].start, 5.85, places=2)
        self.assertAlmostEqual(segments[1].end, 6.45, places=2)

    def test_simultaneous_bubbles_keep_separate_positions(self):
        top_box = (0.10, 0.10, 0.50, 0.20)
        bottom_box = (0.10, 0.70, 0.55, 0.82)
        observations = []
        sample_times = []
        for step in range(8):
            timestamp = 1.0 + step * 0.3
            sample_times.append(timestamp)
            observations.append(Observation(timestamp, "Top bubble", "topbubble", 0.96,
                                            [OCRLine("Top bubble", 0.96, top_box)]))
            observations.append(Observation(timestamp, "Bottom bubble", "bottombubble", 0.96,
                                            [OCRLine("Bottom bubble", 0.96, bottom_box)]))
        segments = _build_segments(observations, 4.0, sample_times)
        self.assertEqual(len(segments), 2)
        texts = sorted(segment.choice.text for segment in segments)
        self.assertEqual(texts, ["Bottom bubble", "Top bubble"])
        top = next(seg for seg in segments if seg.choice.text == "Top bubble")
        bottom = next(seg for seg in segments if seg.choice.text == "Bottom bubble")
        self.assertLess(top.box[1], 0.3)
        self.assertGreater(bottom.box[1], 0.6)

    def test_false_positive_filters(self):
        lines = [[OCRLine("STATION", 0.95, (0.40, 0.05, 0.60, 0.10))] for _ in range(24)]
        keys = _detect_static_overlay_keys(lines)
        self.assertTrue(keys)  # 全程静止文字按固定台标/招牌抑制
        # 侧边气泡只停留几秒（非全程）不能被当成水印误删
        short_lines = [[OCRLine("Bubble on left", 0.95, (0.05, 0.05, 0.28, 0.18))]] * 12
        short_lines += [[] for _ in range(12)]
        self.assertFalse(_detect_static_overlay_keys(short_lines))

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

    def test_vertical_right_edge_subtitle_not_corner_logo(self):
        # 竖排字幕常贴近右侧边缘，但高度很大，不能按角标/水印删除
        vertical = OCRLine("おはようございます", 0.95, (0.90, 0.05, 0.96, 0.60))
        self.assertFalse(_is_corner_line(vertical))
        corner_logo = OCRLine("LOGO", 0.95, (0.91, 0.90, 0.98, 0.95))
        self.assertTrue(_is_corner_line(corner_logo))
        # 画面顶部的艺术字硬字幕检测框变窄时中心也偏左，不能被当成左上角角标删掉
        top_line = OCRLine("「あなたはただ", 0.98, (0.03, 0.03, 0.40, 0.075))
        self.assertFalse(_is_corner_line(top_line))
        engine = HardSubtitleOCRStub()
        observations = engine._build_observations(1.0, [vertical])
        self.assertEqual(len(observations), 1)
        self.assertIn("おはようございます", observations[0].text)

    def test_vertical_subtitle_not_grouped_with_horizontal(self):
        engine = HardSubtitleOCRStub()
        lines = [
            OCRLine("おはようございます", 0.95, (0.78, 0.30, 0.83, 0.80)),
            OCRLine("今日もいい天気ですね", 0.95, (0.30, 0.92, 0.70, 0.97)),
        ]
        observations = engine._build_observations(1.0, lines)
        self.assertEqual(len(observations), 2)
        texts = sorted(obs.text for obs in observations)
        self.assertEqual(texts, ["おはようございます", "今日もいい天気ですね"])


class OcrMarginTests(unittest.TestCase):
    @staticmethod
    def _rect(x1, y1, x2, y2):
        return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)

    def test_horizontal_margin_scales_with_text_height_not_line_length(self):
        # 相同字高、不同行宽：左右每侧留白都应为 0.55×字高（27.5px），而不是按行宽比例变化
        short = _expand_recognition_quad(self._rect(400, 500, 700, 550), 1920, 1080)
        long = _expand_recognition_quad(self._rect(100, 500, 1500, 550), 1920, 1080)
        self.assertAlmostEqual(400 - float(short[:, 0].min()), 27.5, places=3)
        self.assertAlmostEqual(float(short[:, 0].max()) - 700, 27.5, places=3)
        self.assertAlmostEqual(100 - float(long[:, 0].min()), 27.5, places=3)
        self.assertAlmostEqual(float(long[:, 0].max()) - 1500, 27.5, places=3)
        # 上下每侧 0.04×字高 = 2px
        self.assertAlmostEqual(500 - float(short[:, 1].min()), 2.0, places=3)
        self.assertAlmostEqual(float(short[:, 1].max()) - 550, 2.0, places=3)
        # 换到更大字号/更高分辨率：留白与字高同比例放大，相对比例不变
        big = _expand_recognition_quad(self._rect(800, 1000, 1400, 1100), 3840, 2160)
        self.assertAlmostEqual(800 - float(big[:, 0].min()), 55.0, places=3)
        self.assertAlmostEqual(1000 - float(big[:, 1].min()), 4.0, places=3)

    def test_vertical_margin_scales_with_column_width_and_never_widens_columns(self):
        # 相同列宽、不同列长：上下每侧留白都应为 0.32×列宽（25.6px），不随列长膨胀
        short = _expand_recognition_quad(self._rect(1800, 1000, 1880, 1400), 2160, 3840)
        long = _expand_recognition_quad(self._rect(1800, 500, 1880, 2700), 2160, 3840)
        self.assertAlmostEqual(1000 - float(short[:, 1].min()), 25.6, places=3)
        self.assertAlmostEqual(float(short[:, 1].max()) - 1400, 25.6, places=3)
        self.assertAlmostEqual(500 - float(long[:, 1].min()), 25.6, places=3)
        self.assertAlmostEqual(float(long[:, 1].max()) - 2700, 25.6, places=3)
        # 横向不扩：并排竖列保持原列宽，不会吃进相邻列
        for expanded in (short, long):
            self.assertEqual(sorted(set(expanded[:, 0].tolist())), [1800.0, 1880.0])
        # 单字横向短框仍受 35% 阅读长度上限约束：60×60 每侧留白 min(0.55×60, 0.35×60)=21
        single = _expand_recognition_quad(self._rect(500, 500, 560, 560), 2160, 3840)
        self.assertAlmostEqual(500 - float(single[:, 0].min()), 21.0, places=3)
        self.assertAlmostEqual(500 - float(single[:, 1].min()), 2.4, places=3)

    def test_rotated_quad_expands_in_local_text_axes(self):
        # 倾斜文字框按自身阅读方向扩边，而不是轴对齐地乱拉
        angle = np.deg2rad(12.0)
        u = np.array([300 * np.cos(angle), 300 * np.sin(angle)], np.float32)
        v = np.array([50 * np.sin(angle), -50 * np.cos(angle)], np.float32)
        center = np.array([900, 1200], np.float32)
        quad = np.array([center - u / 2 - v / 2, center + u / 2 - v / 2,
                         center + u / 2 + v / 2, center - u / 2 + v / 2], np.float32)
        expanded = _expand_recognition_quad(quad, 2160, 3840)
        top_len = float(np.linalg.norm(expanded[1] - expanded[0]))
        side_len = float(np.linalg.norm(expanded[3] - expanded[0]))
        self.assertAlmostEqual(top_len, 300 + 2 * 27.5, delta=0.2)
        self.assertAlmostEqual(side_len, 50 + 2 * 2, delta=0.2)
        # 中心保持不变
        self.assertAlmostEqual(float(expanded[:, 0].mean()), 900.0, delta=0.2)
        self.assertAlmostEqual(float(expanded[:, 1].mean()), 1200.0, delta=0.2)


class MangaOcrSplitTests(unittest.TestCase):
    def test_low_confidence_horizontal_two_lines_are_split(self):
        class FakeManga(MangaOCR):
            def __init__(self):
                pass

            def _recognize_one(self, image, quad):
                return "合并乱码", 0.62

            def _recognize_rect(self, image, box):
                if box[1] < 60:
                    return "「あなたはただ", 0.98
                return "おっぱいで", 0.99

        fake = FakeManga()
        image = np.zeros((1080, 1920, 3), np.uint8)
        quad = np.array([[62, 36], [992, 36], [992, 129], [62, 129]], np.float32)
        pieces = MangaOCR._recognize_maybe_split(fake, image, quad)
        self.assertEqual([item[0] for item in pieces], ["「あなたはただ", "おっぱいで"])
        self.assertAlmostEqual(pieces[0][2][3], 82.5, places=1)
        self.assertAlmostEqual(pieces[1][2][1], 82.5, places=1)

    def test_projection_bands_supports_arbitrary_line_count_and_spacing(self):
        # 非等距、不同高度、任意三条文字带都能按实际空白自适应切出，不依赖固定行数
        profile = np.zeros(200, np.float32)
        profile[15:40] = 100
        profile[60:110] = 120
        profile[140:165] = 90
        bands = _projection_bands(profile, 8)
        self.assertEqual(len(bands), 3)
        self.assertAlmostEqual(bands[0][0], 14, delta=2)
        self.assertAlmostEqual(bands[1][0], 59, delta=2)
        self.assertAlmostEqual(bands[2][0], 139, delta=2)

    def test_horizontal_alignment_adapts_to_left_center_right(self):
        raw = "first line\nsecond much longer line"
        left = _horizontal_alignment(raw, [(0.10, 0.1, 0.40, 0.2), (0.10, 0.2, 0.70, 0.3)])
        center = _horizontal_alignment(raw, [(0.25, 0.1, 0.55, 0.2), (0.10, 0.2, 0.70, 0.3)])
        right = _horizontal_alignment(raw, [(0.40, 0.1, 0.70, 0.2), (0.10, 0.2, 0.70, 0.3)])
        self.assertEqual(left, "left")
        self.assertEqual(center, "center")
        self.assertEqual(right, "right")
        # 未知/无逐行框时保守按居中处理
        self.assertEqual(_horizontal_alignment("a\nb", None), "center")

    def test_low_confidence_single_line_retries_with_vertical_padding(self):
        class FakeManga(MangaOCR):
            def __init__(self):
                self.calls = 0

            def _recognize_one(self, image, quad):
                return "「どうですか?根本がら", 0.93

            def _recognize_rect(self, image, box):
                self.calls += 1
                if box[1] < 34 or box[3] > 71:
                    return "「どうですか?根本から", 0.992
                return "旧结果", 0.90

        fake = FakeManga()
        image = np.zeros((1080, 1920, 3), np.uint8)
        quad = np.array([[488, 34], [1890, 34], [1890, 71], [488, 71]], np.float32)
        pieces = MangaOCR._recognize_maybe_split(fake, image, quad)
        self.assertEqual(pieces[0][0], "「どうですか?根本から")
        self.assertGreaterEqual(fake.calls, 1)


class AssLayoutTests(unittest.TestCase):
    def test_ass_position_font_and_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out.ass"
            segments = [SubtitleSegment(1.0, 2.0, "Top {title}\nSecond", box=(0.35, 0.10, 0.65, 0.20))]
            self.assertTrue(generate_ass(segments, str(path), layout="follow"))
            content = path.read_text(encoding="utf-8")
            self.assertIn("[V4+ Styles]", content)
            self.assertIn("Style: Default,Arial", content)
            match = re.search(r"\{\\an5\\pos\((\d+),(\d+)\)\\fs(\d+)\}", content)
            self.assertIsNotNone(match)
            self.assertEqual(int(match.group(1)), 960)
            self.assertEqual(int(match.group(2)), 162)
            self.assertIn(r"\{title\}", content)
            self.assertIn(r"\N", content)

    def test_ass_follow_cover_has_blurred_backdrop_and_thicker_outline(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cover.ass"
            segments = [SubtitleSegment(1.0, 2.0, "覆盖测试字幕", box=(0.35, 0.80, 0.65, 0.86))]
            self.assertTrue(generate_ass(segments, str(path), "follow", video_size=(1920, 1080)))
            content = path.read_text(encoding="utf-8")
            styles = {}
            for line in content.splitlines():
                if line.startswith("Style: "):
                    fields = line.split(",")
                    styles[fields[0].split(":", 1)[1].strip()] = fields
            self.assertIn("Cover", styles)
            # 覆盖样式的描边明显大于默认样式
            self.assertGreater(int(styles["Cover"][16]), int(styles["Default"][16]))
            # 背景块：图层 0、半透明黑色、模糊边；文字：图层 1、Cover 样式
            backdrop = re.search(
                r"Dialogue: 0,[^,]*,[^,]*,Default,,0,0,0,,"
                r"\{\\an7\\pos\(\d+,\d+\)\\p1\\1c&H000000&\\1a&H48&\\bord0\\shad0\\blur\d+\}"
                r"m 0 0 l \d+ 0 l \d+ \d+ l 0 \d+\{\\p0\}", content)
            self.assertIsNotNone(backdrop, content)
            self.assertRegex(content, r"Dialogue: 1,[^,]*,[^,]*,Cover,,0,0,0,,\{\\an5\\pos\(\d+,\d+\)\\fs\d+\}")
            # 避让/底部模式不需要覆盖原字幕，不应生成背景块或 Cover 样式
            avoid_path = Path(directory) / "avoid.ass"
            self.assertTrue(generate_ass(segments, str(avoid_path), "avoid", video_size=(1920, 1080)))
            avoid_content = avoid_path.read_text(encoding="utf-8")
            self.assertNotIn(r"\p1", avoid_content)
            self.assertNotIn("Style: Cover,", avoid_content)

    def test_ass_avoid_keeps_horizontal_source_center_and_multiline_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "right.ass"
            text = "「どうですか?根本から先までぜんぶ乳内で包まれてますよ?」"
            segment = SubtitleSegment(1.0, 2.0, text, box=(0.253, 0.029, 0.984, 0.068))
            self.assertTrue(generate_ass([segment], str(path), "avoid", video_size=(1920, 1080)))
            match = re.search(r"\{\\an8\\pos\((\d+),(\d+)\)\\fs(\d+)\}", path.read_text(encoding="utf-8"))
            self.assertIsNotNone(match)
            x = int(match.group(1))
            # 原框中心约 1188；不能因宽度估算偏大被 clamp 拉到左侧（旧版约 975）
            self.assertGreater(x, 1120)
            self.assertLess(x, 1250)

            two = Path(directory) / "two.ass"
            segments = [SubtitleSegment(
                1.0, 2.0, "「えへへ、助かりました!\n近ごろ馬乗り系の資料が不足気味でしたので……」",
                box=(0.0406, 0.0333, 0.6227, 0.1194),
                line_boxes=[(0.0383, 0.0306, 0.6227, 0.075), (0.0383, 0.075, 0.6227, 0.1194)])]
            self.assertTrue(generate_ass(segments, str(two), "avoid", video_size=(1920, 1080)))
            events = [line for line in two.read_text(encoding="utf-8").splitlines()
                      if line.startswith("Dialogue:")]
            self.assertEqual(len(events), 2)
            positions = []
            for line in events:
                match = re.search(r"\{\\an7\\pos\((\d+),(\d+)\)\\fs(\d+)\}", line)
                self.assertIsNotNone(match, line)
                positions.append((int(match.group(1)), int(match.group(2))))
            # 两行保持原左对齐：同一个左锚点（原框左缘约 78px），而不是每行居中
            self.assertEqual(positions[0][0], positions[1][0])
            self.assertTrue(60 <= positions[0][0] <= 90, positions)
            self.assertLess(positions[0][1], positions[1][1])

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

    def test_ass_vertical_text_keeps_right_position(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out.ass"
            segments = [SubtitleSegment(1.0, 2.0, "おはよう", box=(0.88, 0.10, 0.94, 0.60))]
            self.assertTrue(generate_ass(segments, str(path), layout="follow"))
            content = path.read_text(encoding="utf-8")
            match = re.search(r"\{\\an5\\pos\((\d+),(\d+)\)\\fs(\d+)\}", content)
            self.assertIsNotNone(match)
            self.assertGreater(int(match.group(1)), 1500)  # 仍在右侧竖排位置，而不是居中
            self.assertIn(r"お\Nは\Nよ\Nう", content)

    def test_ass_layout_modes_avoid_and_bottom(self):
        with tempfile.TemporaryDirectory() as directory:
            source_box = (0.40, 0.30, 0.60, 0.38)
            segments = [
                SubtitleSegment(1.0, 2.0, "Line A", box=source_box),
                SubtitleSegment(1.0, 2.0, "Line B", box=source_box),
            ]
            avoid_path = Path(directory) / "avoid.ass"
            self.assertTrue(generate_ass(segments, str(avoid_path), layout="avoid"))
            positions = re.findall(r"\{\\an8\\pos\((\d+),(\d+)\)\\fs(\d+)\}",
                                   avoid_path.read_text(encoding="utf-8"))
            self.assertEqual(len(positions), 2)
            self.assertEqual(positions[0][0], positions[1][0])
            self.assertNotEqual(positions[0][1], positions[1][1])  # 第二条自动向下找空位
            bottom_path = Path(directory) / "bottom.ass"
            self.assertTrue(generate_ass(segments, str(bottom_path), layout="bottom"))
            self.assertNotIn(r"\pos(", bottom_path.read_text(encoding="utf-8"))

    def test_ass_avoid_keeps_vertical_and_stays_inside_screen(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "avoid.ass"
            # 右侧竖排长句：避让布局应保持竖排（逐字换行），并放到原文字框左侧等附近空位
            segments = [SubtitleSegment(
                1.0, 2.0, "とても長い縦書きの台詞がここに入ります",
                box=(0.88, 0.10, 0.91, 0.72))]
            self.assertTrue(generate_ass(segments, str(path), layout="avoid"))
            content = path.read_text(encoding="utf-8")
            self.assertIn(r"\N", content)
            match = re.search(r"\{\\an8\\pos\((\d+),(\d+)\)\\fs(\d+)\}", content)
            self.assertIsNotNone(match)
            x, y, font_size = map(int, match.groups())
            self.assertGreater(x, 960)  # 仍在右侧附近找空位，而不是挪到底部居中
            self.assertTrue(10 <= x <= 1910)
            self.assertTrue(10 <= y <= 1070)
            self.assertLessEqual(font_size, 48)

    def test_ass_avoid_shrinks_without_auto_wrapping_when_crowded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "crowded.ass"
            long_text = (
                "とても長い字幕テキストが画面いっぱいに広がる場合の自動折り返しテストです。"
                "この文章は一行では画面の幅に収まらないため、自動改行されずに字号缩小されます。")
            segments = [SubtitleSegment(1.0, 2.0, long_text, box=(0.08, 0.45, 0.92, 0.55))]
            self.assertTrue(generate_ass(segments, str(path), layout="avoid"))
            content = path.read_text(encoding="utf-8")
            match = re.search(r"\{\\an8\\pos\((\d+),(\d+)\)\\fs(\d+)\}(.*)", content)
            self.assertIsNotNone(match)
            x, y, font_size = map(int, match.group(1, 2, 3))
            body = match.group(4)
            self.assertTrue(10 <= x <= 1910)
            self.assertTrue(10 <= y <= 1070)
            self.assertLess(font_size, 96)
            self.assertNotIn(r"\N", body)  # 不自动增加换行，只缩小字号

    def test_ass_uses_real_video_resolution_and_matches_vertical_font(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "portrait.ass"
            # 2160×3840 竖屏：原文字框宽约 0.06、高约 0.5，18 字竖排
            text = "「主さま、お湯加減はいかがですか？」"
            segments = [SubtitleSegment(1.0, 2.0, text, box=(0.86, 0.03, 0.92, 0.52))]
            self.assertTrue(generate_ass(segments, str(path), "follow", video_size=(2160, 3840)))
            content = path.read_text(encoding="utf-8")
            self.assertIn("PlayResX: 2160", content)
            self.assertIn("PlayResY: 3840", content)
            self.assertNotIn("PlayResX: 1920", content)
            match = re.search(r"\{\\an5\\pos\((\d+),(\d+)\)\\fs(\d+)\}", content)
            self.assertIsNotNone(match)
            x, y, font_size = map(int, match.groups())
            # 字号与原竖排字大小接近（标定后约 100~110），而不是按旧公式算小到 85 或放大到 170+
            self.assertTrue(95 <= font_size <= 115, font_size)
            # 整个竖列都在 3840 高度内（libass 行距约 1×字号）
            self.assertTrue(font_size * 1.02 * len(text) <= 3840)
            self.assertGreater(x, 1700)
            self.assertTrue(0 <= y <= 3840)

    def test_ass_horizontal_font_matches_box_and_preserves_original_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wide.ass"
            segments = [SubtitleSegment(1.0, 2.0, "短句", box=(0.30, 0.80, 0.70, 0.85))]
            self.assertTrue(generate_ass(segments, str(path), "follow", video_size=(1920, 1080)))
            content = path.read_text(encoding="utf-8")
            match = re.search(r"\{\\an5\\pos\((\d+),(\d+)\)\\fs(\d+)\}", content)
            self.assertIsNotNone(match)
            x, y, font_size = map(int, match.groups())
            # 框高 54px、单行 -> 标定后字号约 61（与原字幕字号一致，不再算小一号）
            self.assertTrue(50 <= font_size <= 70, font_size)
            self.assertEqual(x, 960)
            self.assertTrue(0 <= y <= 1080)

            long_text = (
                "This is a very long translated subtitle that cannot fit on a single line "
                "of a 1920x1080 canvas, so it must stay on one line and shrink instead of wrapping.")
            long_path = Path(directory) / "long.ass"
            self.assertTrue(generate_ass(
                [SubtitleSegment(1.0, 2.0, long_text, box=(0.30, 0.80, 0.70, 0.85))],
                str(long_path), "follow", video_size=(1920, 1080)))
            long_content = long_path.read_text(encoding="utf-8")
            match = re.search(r"\{\\an5\\pos\((\d+),(\d+)\)\\fs(\d+)\}(.*)", long_content)
            self.assertIsNotNone(match)
            body = match.group(4)
            self.assertNotIn(r"\N", body)  # 不自动换行，只缩小字号
            two_line = Path(directory) / "two.ass"
            self.assertTrue(generate_ass(
                [SubtitleSegment(1.0, 2.0, "原文第一行\n原文第二行", box=(0.30, 0.72, 0.70, 0.85))],
                str(two_line), "follow", video_size=(1920, 1080)))
            two_body = re.search(r"\\fs(\d+)\}(.*)", two_line.read_text(encoding="utf-8")).group(2)
            self.assertEqual(two_body.count(r"\N"), 1)  # 原两行就是两行

    def test_ass_vertical_multicolumn_preserves_columns_and_right_to_left_order(self):
        with tempfile.TemporaryDirectory() as directory:
            text = "「トアです。\nお背中を流しに参りました」"
            box = (0.84, 0.03, 0.94, 0.62)
            for layout in ("follow", "avoid"):
                path = Path(directory) / f"{layout}.ass"
                self.assertTrue(generate_ass(
                    [SubtitleSegment(5.7, 9.59, text, box=box)], str(path), layout,
                    video_size=(2160, 3840)))
                content = path.read_text(encoding="utf-8")
                dialogues = [line for line in content.splitlines() if line.startswith("Dialogue:")]
                text_dialogues = [line for line in dialogues if r"\p1" not in line]
                self.assertEqual(len(text_dialogues), 2, content)  # 两列各一个事件，不能压成一行
                self.assertEqual(len(dialogues), 3 if layout == "follow" else 2, content)
                positions = {}
                for line in text_dialogues:
                    match = re.search(r"\\pos\((\d+),(\d+)\)\\fs(\d+)\}(.*)", line)
                    self.assertIsNotNone(match)
                    x = int(match.group(1))
                    body = match.group(4)
                    self.assertIn(r"\N", body)
                    if "ト" in body:
                        positions["short"] = x
                    if "お" in body:
                        positions["long"] = x
                self.assertIn("short", positions)
                self.assertIn("long", positions)
                # 原排版：短列「トアです。在最右边，长列在其左侧
                self.assertGreater(positions["short"], positions["long"], (layout, positions))

    def test_ass_vertical_single_column_is_not_split_into_two(self):
        # 原字幕只有一列时绝不能再按框宽高自动拆成两列（原视频 1:03 的问题）
        text = "「んっ、しょ……ふ…はぁっ、ん……おちんちん固い、あつい……」"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "onecol.ass"
            box = (0.893, 0.026, 0.947, 0.905)
            segments = [SubtitleSegment(62.37, 66.37, text, box=box)]
            self.assertTrue(generate_ass(segments, str(path), "follow", video_size=(2160, 3840)))
            content = path.read_text(encoding="utf-8")
            dialogues = [line for line in content.splitlines() if line.startswith("Dialogue:")]
            text_dialogues = [line for line in dialogues if r"\p1" not in line]
            self.assertEqual(len(text_dialogues), 1, content)
            self.assertEqual(len(dialogues), 2, content)  # 1 条覆盖暗底 + 1 列文字
            match = re.search(r"\\pos\((\d+),(\d+)\)\\fs(\d+)\}", text_dialogues[0])
            self.assertIsNotNone(match)
            font_size = int(match.group(3))
            self.assertTrue(95 <= font_size <= 130, font_size)

    def test_vertical_fragments_in_same_column_are_merged(self):
        # 检测器把同一竖列切成上下两段（x 相同）时，必须拼回同一列，而不是当成两列
        class Stub:
            language = "ja"
            config = type("C", (), {"scan_scope": "full"})()

        lines = [
            OCRLine("「んっ、しょ……ふ…はぁっ、ん……おちんちん固い、", 0.93, (0.893, 0.026, 0.947, 0.757)),
            OCRLine("あつい……」", 0.94, (0.893, 0.746, 0.944, 0.905)),
        ]
        observations = HardSubtitleOCR._build_observations(Stub(), 63.0, lines, set())
        self.assertEqual(len(observations), 1)
        self.assertNotIn("\n", observations[0].text)
        self.assertTrue(observations[0].text.endswith("あつい……」"))

    def test_ssa_uses_real_resolution_and_font(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out.ssa"
            segments = [SubtitleSegment(1.0, 2.0, "テスト", box=(0.40, 0.80, 0.60, 0.85))]
            self.assertTrue(generate_output(segments, str(path), "ssa", video_size=(1080, 1920)))
            content = path.read_text(encoding="utf-8")
            self.assertIn("PlayResX: 1080", content)
            self.assertIn("PlayResY: 1920", content)
            self.assertIn(r"\pos(", content)
            self.assertIn(r"\fs", content)


class TextCleanupTests(unittest.TestCase):
    def test_ocr_polish_and_dedup(self):
        self.assertEqual(polish_text(" お は よ う  。 ", "ocr"), "おはよう。")
        self.assertEqual(polish_text("hello ,  world\u200b", "subtitle"), "hello, world")
        # 竖排多列的换行必须保留，不能被“去 CJK 间空格”合并成一行
        self.assertEqual(polish_text("「トアです。\nお背中", "ocr"), "「トアです。\nお背中")
        first = SubtitleSegment(1.0, 1.6, "おはよう", box=(0.80, 0.20, 0.85, 0.50))
        duplicate = SubtitleSegment(1.3, 2.0, "お は よ う", box=(0.805, 0.21, 0.85, 0.50))
        other = SubtitleSegment(1.0, 2.0, "さようなら", box=(0.20, 0.20, 0.25, 0.50))
        kept, stats = dedup_ocr_segments([first, duplicate, other])
        self.assertEqual(len(kept), 2)
        self.assertGreaterEqual(stats["merged"], 1)
        self.assertAlmostEqual(kept[0].start, 1.0)
        self.assertAlmostEqual(kept[0].end, 2.0)
        # 不同位置同时出现的相同文字（两个气泡）不会被误合并
        left = SubtitleSegment(1.0, 2.0, "はい", box=(0.10, 0.20, 0.20, 0.28))
        right = SubtitleSegment(1.0, 2.0, "はい", box=(0.70, 0.20, 0.80, 0.28))
        kept2, _ = dedup_ocr_segments([left, right])
        self.assertEqual(len(kept2), 2)

    def test_asr_tidy_merges_dedups_and_extends_min_duration(self):
        cues = [
            (0.0, 0.4, "ありがとう"),
            (0.5, 0.9, "ありがとう"),          # 重复幻觉 -> 合并
            (2.0, 2.3, "今日はいい"),          # 未结束句
            (2.4, 3.0, "天気ですね。"),        # 相邻同句 -> 合并
            (5.0, 5.1, "はい"),                # 过短 -> 延长到最短显示时长
        ]
        tidied, stats = tidy_asr_cues(cues)
        self.assertGreaterEqual(stats["merged"], 2)
        self.assertEqual(len(tidied), 3)
        self.assertEqual(tidied[1][2], "今日はいい天気ですね。")
        self.assertGreaterEqual(tidied[2][1] - tidied[2][0], 0.6)
        for previous, current in zip(tidied, tidied[1:]):
            self.assertLessEqual(previous[1], current[0] + 0.02)


class OcrTrackingTests(unittest.TestCase):
    def test_vertical_columns_sorted_right_to_left(self):
        class Stub:
            language = "ja"
            config = type("C", (), {"scan_scope": "full"})()

        lines = [
            OCRLine("お背中を流しに参りました」", 0.99, (0.50, 0.03, 0.56, 0.50)),
            OCRLine("「トアです。", 0.99, (0.56, 0.03, 0.62, 0.22)),
        ]
        observations = HardSubtitleOCR._build_observations(Stub(), 5.7, lines, set())
        self.assertEqual(len(observations), 1)
        self.assertEqual(observations[0].text.split("\n"),
                         ["「トアです。", "お背中を流しに参りました」"])

    def test_moving_decoration_is_filtered_by_stability(self):
        sample_times = [round(i * 0.25, 2) for i in range(0, 40)]
        observations = []
        # 装饰物移动：同一误检字符位置持续漂移，应被过滤
        for index in range(24, 32):
            x = 0.30 + (index - 24) * 0.02
            box = (x, 0.20, x + 0.04, 0.24)
            observations.append(Observation(
                sample_times[index], "ハ", "ハ", 0.95, [OCRLine("ハ", 0.95, box)]))
        # 真实稳定的单字符字幕：位置固定、持续 > 1 秒，应保留
        stable_box = (0.84, 0.30, 0.88, 0.34)
        for index in range(8, 16):
            observations.append(Observation(
                sample_times[index], "え", "え", 0.95, [OCRLine("え", 0.95, stable_box)]))
        segments = _build_segments(observations, 10.0, sample_times)
        texts = [segment.choice.text for segment in segments]
        self.assertIn("え", texts)
        self.assertNotIn("ハ", texts)

    def test_overlapping_similar_segments_are_merged(self):
        obs_a = Observation(1.0, "今日はいい天気", "今日はいい天気", 0.9, [])
        obs_b = Observation(1.2, "今日はいい天気です", "今日はいい天気です", 0.95, [])
        seg_a = WorkSegment([obs_a], 0, 0, TextChoice("今日はいい天気", 0.9, 0.8, False, []),
                            start=1.0, end=2.0, box=(0.8, 0.1, 0.9, 0.5))
        seg_b = WorkSegment([obs_b], 1, 1, TextChoice("今日はいい天気です", 0.95, 0.9, False, []),
                            start=1.2, end=3.0, box=(0.8, 0.1, 0.9, 0.5))
        merged = _merge_overlapping_ocr_segments([seg_a, seg_b])
        self.assertEqual(len(merged), 1)
        self.assertAlmostEqual(merged[0].start, 1.0)
        self.assertAlmostEqual(merged[0].end, 3.0)
        self.assertEqual(merged[0].choice.text, "今日はいい天気です")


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

    def test_leading_silence_trimmed_for_whisper_fallback(self):
        sample_rate = 16000
        audio = np.zeros(sample_rate * 3, dtype=np.float32)
        t = np.arange(int(sample_rate * 1.0)) / sample_rate
        tone = 0.25 * np.sin(2 * np.pi * 440 * t) * np.hanning(len(t))
        audio[int(sample_rate * 1.0):int(sample_rate * 1.0) + len(tone)] = tone
        # 无词级时间戳时整段可能从 0 秒开始，开头 1 秒静音应被裁到语音起点之前
        trimmed = trim_cues_to_speech([(0.0, 2.2, "hello")], audio, sample_rate)
        self.assertGreater(trimmed[0][0], 0.6)
        self.assertLess(trimmed[0][0], 1.05)


    def test_parakeet_japanese_variant_language(self):
        self.assertFalse(parakeet_language_supported("parakeet-tdt-0.6b-v3", "ja"))
        self.assertFalse(parakeet_language_supported("parakeet-tdt-0.6b-v3", "zh"))
        self.assertTrue(parakeet_language_supported("parakeet-tdt-0.6b-ja", "ja"))
        self.assertTrue(parakeet_language_supported("parakeet-tdt-0.6b-ja", "auto"))
        self.assertFalse(parakeet_language_supported("parakeet-tdt-0.6b-ja", "zh"))
        self.assertTrue(parakeet_language_supported("parakeet-tdt-0.6b-v3", "en"))

    def test_new_asr_engines_and_japanese_only_options(self):
        import json
        cases = {
            "qwen3_asr": ({"model_type": "qwen3_asr",
                           "architectures": ["Qwen3ASRForConditionalGeneration"]}, "qwen"),
            "parakeet_ctc": ({"model_type": "parakeet_ctc",
                              "architectures": ["ParakeetForCTC"]}, "parakeet_ctc"),
            "parakeet_tdt": ({"model_type": "parakeet_tdt",
                              "architectures": ["ParakeetForTDT"]}, "parakeet"),
        }
        with tempfile.TemporaryDirectory() as directory:
            for name, (config, expected) in cases.items():
                model_dir = Path(directory) / name
                model_dir.mkdir()
                (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
                self.assertEqual(detect_engine(str(model_dir)), expected)
            whisper_dir = Path(directory) / "anime-whisper"
            whisper_dir.mkdir()
            (whisper_dir / "config.json").write_text("{}", encoding="utf-8")
            (whisper_dir / "model.bin").write_bytes(b"x")
            self.assertEqual(detect_engine(str(whisper_dir)), "whisper")

        from subtitle_studio import build_language_options, resolve_language_codes
        rules = [("parakeet-tdt-0.6b-ja", ["ja"]), ("anime-whisper", ["ja"]),
                 ("Qwen3-ASR-0.6B", ["ja"]), ("faster-whisper-*", ["auto", "ja"])]
        for model in ("parakeet-tdt-0.6b-ja", "anime-whisper", "Qwen3-ASR-0.6B"):
            codes = resolve_language_codes("asr", model, rules)
            labels, mapping = build_language_options(codes, {"ja": "日文"})
            self.assertEqual(labels, ["日文"])  # 日语专用模型只提供日语选项
            self.assertEqual(mapping, {"日文": "ja"})

    def test_vad_methods_and_short_noise_filter(self):
        sample_rate = 16000
        audio = np.zeros(sample_rate * 2, dtype=np.float32)
        t = np.arange(int(sample_rate * 0.6)) / sample_rate
        audio[int(sample_rate * 0.4):int(sample_rate * 0.4) + len(t)] = (
            0.25 * np.sin(2 * np.pi * 440 * t))
        energy_chunks = speech_chunks(audio, sample_rate, method="energy")
        self.assertEqual(len(energy_chunks), 1)
        self.assertLess(energy_chunks[0][0], 0.5)
        self.assertGreater(energy_chunks[0][1], 0.9)
        silence = np.zeros(sample_rate, dtype=np.float32)
        self.assertEqual(speech_chunks(silence, sample_rate, method="energy"), [])


class AsrHelperTests(unittest.TestCase):
    def test_split_ctc_text_cues_keeps_text_and_time(self):
        cues = split_ctc_text_cues(10.0, 19.0, "今日は晴れです。明日は雨です。")
        self.assertEqual(len(cues), 2)
        self.assertAlmostEqual(cues[0][0], 10.0)
        self.assertAlmostEqual(cues[-1][1], 19.0)
        self.assertEqual("".join(cue[2] for cue in cues), "今日は晴れです。明日は雨です。")
        self.assertAlmostEqual(cues[0][1], cues[1][0])

    def test_whisper_alignment_known_safe_and_missing_model(self):
        self.assertTrue(whisper_word_timestamps_supported("faster-whisper-large-v3"))
        self.assertFalse(whisper_word_timestamps_supported("not-a-real-model-dir"))

    def test_multichannel_downmix_keeps_center_dialogue(self):
        self.assertIsNone(_multichannel_downmix_filter(2))
        downmix = _multichannel_downmix_filter(6)
        self.assertIsNotNone(downmix)
        self.assertIn("FC", downmix)
        self.assertIn("pan=mono", downmix)

    def test_manga_ocr_implausible_short_text_filter(self):
        from tools.manga_ocr import MangaOCR

        # 背景色块/装饰条：低置信短文本且平均字宽远大于字高
        self.assertTrue(MangaOCR._is_implausible_line("OOC", 0.66, [1488, 1882, 1876, 1942]))
        self.assertTrue(MangaOCR._is_implausible_line("ーーーー", 0.69, [1368, 1870, 1884, 1950]))
        # 正常字幕（含短行）保留
        self.assertFalse(MangaOCR._is_implausible_line("Quite possibly.", 0.99, [685, 1989, 1367, 2069]))
        self.assertFalse(MangaOCR._is_implausible_line("（一浩）わお", 0.95, [800, 990, 1040, 1035]))
        self.assertFalse(MangaOCR._is_implausible_line("OOC", 0.96, [1488, 1882, 1876, 1942]))


class OptionalModelSpecTests(unittest.TestCase):
    def test_optional_models_include_required_entries(self):
        import download_optional_models as downloader

        specs = {spec["key"]: spec for spec in downloader.OPTIONAL_MODELS}
        for key in ("PP-OCRv5_server", "parakeet-tdt-0.6b-v3", "anime-whisper", "Qwen3-ASR-0.6B"):
            self.assertIn(key, specs)
        ocr = specs["PP-OCRv5_server"]
        self.assertEqual(ocr["kind"], "ocr")
        repos = [source["repo"] for source in downloader.spec_sources(ocr)]
        self.assertEqual(repos, ["PaddlePaddle/PP-OCRv5_server_det",
                                 "PaddlePaddle/PP-OCRv5_server_rec"])
        source = downloader.spec_sources(ocr)[0]
        self.assertEqual(downloader.source_target(ocr, source).name, "det")


class HardSubtitleOCRStub(HardSubtitleOCR):
    """绕过模型初始化，只测试纯 Python 过滤逻辑。"""

    def __init__(self):
        self.config = OCRConfig(min_confidence=0.38, scan_scope="full")
        self.language = "any"


if __name__ == "__main__":
    unittest.main(verbosity=2)
