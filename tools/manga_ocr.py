# -*- coding: utf-8 -*-
"""PP-OCRv6-Manga ONNX 推理（艺术字 / 竖排日文、中文增强）。

模型与后处理来源：
- neavo/PP-OCRv6-Manga（Apache-2.0，上游 Kellenok/PP-OCRv6_manga）
- DB 后处理思路参考 RapidOCR（Apache-2.0）
默认用 CPU onnxruntime 推理；若运行环境装有 onnxruntime-gpu（CUDA）或
onnxruntime-directml 且初始化成功，会自动优先 GPU，失败则回退 CPU。
不依赖 Paddle，可与现有 PP-OCRv6 Paddle 引擎模型共存于
models/ocr/<模型名>/{det,rec}，通过 det/manga_det.onnx + rec/manga_rec.onnx 自动识别。
"""
from __future__ import annotations

import os
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np

_DETECTION_SIDE = 960
_DETECTION_THRESHOLD = 0.15
_DETECTION_BOX_THRESHOLD = 0.25
_DETECTION_UNCLIP = 1.4
_RECOGNITION_HEIGHT = 48
# 识别裁剪留白按“字高/字宽”而不是整行宽度或整列高度计算：
# - 被检测框切掉的句末句号、括号、列尾引号需要约几分之一字号的余量；
# - 用固定百分比乘行宽/列高时，短句余量不足、长句余量过大，换字号/分辨率就会失效。
# 横排沿阅读方向每侧扩 0.55 字高，上下每侧扩 0.04 字高稳定贴边小假名；
# 竖排只沿列方向每侧扩约 0.32 字宽（约等于竖排标点一个字符格所需的余量），
# 不横向扩，避免并排竖列互相串字，也避免余量过大把背景图案误识成爱心/符号。
_LINE_MARGIN_RATIO = 0.55
_VERTICAL_MARGIN_RATIO = 0.32
_CROSS_MARGIN_RATIO = 0.04
_ALONG_EDGE_CAP = 0.35  # 单字/超短框每侧留白不超过阅读方向长度的 35%，防止吃进相邻文字
# 低置信短文本的平均字宽若超过字高的该倍数，基本是背景色块/装饰条被误检成文字
_MAX_SHORT_CHAR_ASPECT = 1.4
_MAX_SHORT_LEN = 4
_SHORT_MAX_CONFIDENCE = 0.75
_DETECTION_MIN_SIZE = 3
_DETECTION_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_DETECTION_STD = np.array([0.229, 0.224, 0.225], np.float32)


def _expand_recognition_quad(quad: np.ndarray, frame_w: int, frame_h: int) -> np.ndarray:
    """按字号（框的短边）在四边形局部坐标系内扩边，返回裁剪到画面内的新四边形。

    留白量与文字尺寸成正比，与字幕长短、视频分辨率无关；横排沿阅读方向扩左右、
    垂直方向留少量上下余量；竖排只沿列方向扩上下，保持列宽不变以免并排竖列串字。
    """
    points = np.asarray(quad, np.float32)
    center = points.mean(axis=0)
    u_vec = ((points[1] - points[0]) + (points[2] - points[3])) / 2.0
    v_vec = ((points[3] - points[0]) + (points[2] - points[1])) / 2.0
    u_len = float(np.linalg.norm(u_vec))
    v_len = float(np.linalg.norm(v_vec))
    if u_len < 1e-3 or v_len < 1e-3:
        clipped = points.copy()
        clipped[:, 0] = np.clip(clipped[:, 0], 0.0, frame_w - 1.0)
        clipped[:, 1] = np.clip(clipped[:, 1], 0.0, frame_h - 1.0)
        return clipped
    u_hat = u_vec / u_len
    v_hat = v_vec / v_len
    if u_len >= v_len:
        # 横排：u 为阅读方向，v 为行高方向；行高 ≈ 字高
        glyph = v_len
        pad_u = min(_LINE_MARGIN_RATIO * glyph, _ALONG_EDGE_CAP * u_len)
        pad_v = _CROSS_MARGIN_RATIO * glyph
    else:
        # 竖排：v 为阅读方向，u 为列宽方向；列宽 ≈ 字宽；横向不扩避免串列
        glyph = u_len
        pad_u = 0.0
        pad_v = min(_VERTICAL_MARGIN_RATIO * glyph, _ALONG_EDGE_CAP * v_len)
    expanded = points.copy()
    for index, point in enumerate(points):
        relative = point - center
        sign_u = 1.0 if float(np.dot(relative, u_hat)) >= 0.0 else -1.0
        sign_v = 1.0 if float(np.dot(relative, v_hat)) >= 0.0 else -1.0
        expanded[index] = point + u_hat * (sign_u * pad_u) + v_hat * (sign_v * pad_v)
    expanded[:, 0] = np.clip(expanded[:, 0], 0.0, frame_w - 1.0)
    expanded[:, 1] = np.clip(expanded[:, 1], 0.0, frame_h - 1.0)
    return expanded


def _axis_edge_profile(image: np.ndarray, x1: float, y1: float, x2: float, y2: float,
                       axis: int) -> np.ndarray | None:
    """计算框内边缘能量在某一轴上的投影。

    axis=1 得到逐行能量（用于横排多行分行），axis=0 得到逐列能量（用于竖排多列分列）。
    """
    frame_h, frame_w = image.shape[:2]
    ix1 = max(0, min(frame_w - 1, int(round(min(x1, x2)))))
    ix2 = max(ix1 + 1, min(frame_w, int(round(max(x1, x2)))))
    iy1 = max(0, min(frame_h - 1, int(round(min(y1, y2)))))
    iy2 = max(iy1 + 1, min(frame_h, int(round(max(y1, y2)))))
    crop = image[iy1:iy2, ix1:ix2]
    if crop.size == 0:
        return None
    if crop.ndim == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop
    edges = cv2.Canny(gray, 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    profile = edges.sum(axis=axis).astype(np.float32)
    return profile if profile.size >= 2 else None


def _projection_bands(profile: np.ndarray | None, min_band: float) -> list[tuple[float, float]]:
    """从边缘投影里自适应找文字带（行/列）：不假设固定行数或等宽，只按实际空白间隙切分。"""
    if profile is None or profile.size < 4 or float(profile.max()) <= 1e-3:
        return []
    smooth = cv2.GaussianBlur(
        profile.reshape(1, -1), (0, 0), sigmaX=max(1.0, min_band * 0.12)).reshape(-1)
    peak = float(smooth.max())
    if peak <= 1e-3:
        return []
    active = smooth >= max(1.0, peak * 0.06)
    runs: list[tuple[int, int]] = []
    start = None
    for index, value in enumerate(active):
        if value and start is None:
            start = index
        elif not value and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(active)))
    if not runs:
        return []
    merged: list[tuple[int, int]] = []
    for start_index, end_index in runs:
        if merged:
            prev_start, prev_end = merged[-1]
            gap = start_index - prev_end
            smaller = min(prev_end - prev_start, end_index - start_index)
            # 字内/行内的细小空隙合并；真正的行间/列间空白保留
            if gap <= max(2, int(0.18 * smaller)):
                merged[-1] = (prev_start, end_index)
                continue
        merged.append((start_index, end_index))
    bands: list[tuple[float, float]] = []
    for start_index, end_index in merged:
        if end_index - start_index < min_band:
            continue
        if float(smooth[start_index:end_index].max()) < peak * 0.15:
            continue
        bands.append((float(start_index), float(end_index)))
    return bands if len(bands) >= 2 else []


def _text_units(text: str) -> float:
    """文本的相对宽度单位，用于按实际像素能量估计每行在原字幕块里的水平范围。"""
    import unicodedata

    total = 0.0
    for char in str(text):
        if char.isspace():
            total += 0.3
        elif unicodedata.east_asian_width(char) in ("W", "F"):
            total += 1.0
        else:
            total += 0.54
    return max(0.5, total)


def _localize_horizontal_pieces(image: np.ndarray,
                                pieces: list[tuple[str, float, list[float]]],
                                union_x1: float, union_x2: float
                                ) -> list[tuple[str, float, list[float]]]:
    """自适应推断横排每行在原检测框内的实际水平范围（左/中/右对齐都适用）。

    不靠固定位置阈值：同一字幕块内各行字号相同，行宽应与文字宽度成正比；对每一行
    按该宽度在真实像素边缘能量上滑动，能量最高的位置就是该行实际占用的区间。
    """
    if len(pieces) <= 1:
        return pieces
    width = union_x2 - union_x1
    if width <= 4.0:
        return pieces
    unit_values = [_text_units(item[0]) for item in pieces]
    max_units = max(unit_values)
    localized: list[tuple[str, float, list[float]]] = []
    for (text, score, box), units in zip(pieces, unit_values):
        y1, y2 = box[1], box[3]
        profile = _axis_edge_profile(image, union_x1, y1, union_x2, y2, 0)
        if profile is None or profile.size < 4 or float(profile.max()) <= 1e-3:
            localized.append((text, score, box))
            continue
        smooth = cv2.GaussianBlur(
            profile.reshape(1, -1), (0, 0), sigmaX=max(1.5, width * 0.003)).reshape(-1)
        # 短行（1~2 字）初始识别可能漏标点导致 units 偏小；窗口至少按行高的 1.6 倍，
        # 才能覆盖真实墨迹宽度，再由边缘能量峰值定位。
        estimated = int(round(smooth.size * max(units, 0.5) / max(1.0, max_units)))
        minimum = int(round((y2 - y1) * 1.6))
        window = max(4, min(smooth.size, max(estimated, minimum)))
        if window >= smooth.size:
            start = 0
        else:
            cumulative = np.concatenate([[0.0], np.cumsum(smooth)])
            sums = cumulative[window:] - cumulative[:-window]
            best_index = int(np.argmax(sums))
            best_score = float(sums[best_index])
            if best_score <= 1e-3:
                start = best_index
            else:
                # 窗口略宽于实际墨迹时最高分平台会有多个并列位置；取平台中点，
                # 避免 argmax 偏向最左端而把居中对齐误判成左对齐。
                left = best_index
                while left > 0 and float(sums[left - 1]) >= best_score * 0.985:
                    left -= 1
                right = best_index
                while right + 1 < sums.size and float(sums[right + 1]) >= best_score * 0.985:
                    right += 1
                start = (left + right) // 2
        scale = width / float(profile.size)
        new_x1 = union_x1 + start * scale
        new_x2 = union_x1 + (start + window) * scale
        if new_x2 - new_x1 < 4.0:
            localized.append((text, score, box))
        else:
            localized.append((text, score, [new_x1, y1, new_x2, y2]))
    return localized


def _split_candidates(image: np.ndarray, x1: float, y1: float, x2: float, y2: float,
                      horizontal: bool, frame_width: float, frame_height: float
                      ) -> list[list[tuple[float, float]]]:
    """生成可能的多行/多列切分方案：优先按像素投影自适应切，必要时再按等分兜底。"""
    axis_start = y1 if horizontal else x1
    axis_len = (y2 - y1) if horizontal else (x2 - x1)
    frame_axis = frame_height if horizontal else frame_width
    min_band = max(3.0, frame_axis * 0.008)
    max_bands = min(10, max(2, int(axis_len / max(6.0, frame_axis * 0.018))))
    candidates: list[list[tuple[float, float]]] = []
    seen: set[tuple[int, ...]] = set()

    def add(intervals: list[tuple[float, float]]) -> None:
        if len(intervals) < 2 or len(intervals) > max_bands:
            return
        key = tuple(round(value) for pair in intervals for value in pair)
        if key not in seen:
            seen.add(key)
            candidates.append(intervals)

    # 先尝试按可能的行数/列数等分（同字号字幕各行高度通常接近，优先保证不切到字），
    # 再把像素投影找到的非等距实际文字带作为候选；最终由识别置信度决定采用哪个。
    for count in range(2, max_bands + 1):
        step = axis_len / count
        add([(axis_start + step * index, axis_start + step * (index + 1))
             for index in range(count)])
    profile = _axis_edge_profile(image, x1, y1, x2, y2, 1 if horizontal else 0)
    pixel_bands = _projection_bands(profile, min_band)
    if 2 <= len(pixel_bands) <= max_bands:
        add([(axis_start + a, axis_start + b) for a, b in pixel_bands])
    return candidates


class MangaOCR:
    """PP-OCRv6-Manga 检测 + 识别，返回与 PaddleOCR 兼容的文本/分数/像素框。"""

    def __init__(self, model_dir: str | Path):
        import onnxruntime as ort

        self.model_dir = Path(model_dir)
        det_path = self.model_dir / "det" / "manga_det.onnx"
        rec_path = self.model_dir / "rec" / "manga_rec.onnx"
        if not det_path.is_file() or not rec_path.is_file():
            raise RuntimeError(
                f"PP-OCRv6-Manga 模型不完整：需要 det\\manga_det.onnx 与 rec\\manga_rec.onnx（{self.model_dir}）"
            )
        dict_path = self.model_dir / "ppocrv6_dict.txt"
        if not dict_path.is_file():
            dict_path = self.model_dir / "rec" / "ppocrv6_dict.txt"
        if not dict_path.is_file():
            raise RuntimeError(f"PP-OCRv6-Manga 缺少字符表 ppocrv6_dict.txt（{self.model_dir}）")
        chars = [line.rstrip("\r\n") for line in dict_path.read_text(encoding="utf-8").splitlines()]
        self.vocab = ["blank"] + chars + [" "]

        options = ort.SessionOptions()
        options.intra_op_num_threads = min(8, max(1, os.cpu_count() or 1))
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        # 优先使用可用的 GPU 执行提供器（需运行时安装 onnxruntime-gpu + CUDA/cuDNN，
        # 或 onnxruntime-directml）；未安装/初始化失败时自动退回 CPU。
        available = set(ort.get_available_providers())
        provider_attempts: list[list[str]] = []
        for gpu_provider in ("CUDAExecutionProvider", "DmlExecutionProvider"):
            if gpu_provider in available:
                provider_attempts.append([gpu_provider, "CPUExecutionProvider"])
        provider_attempts.append(["CPUExecutionProvider"])

        def create_session(model_bytes: bytes):
            last_error: Exception | None = None
            for providers in provider_attempts:
                try:
                    session = ort.InferenceSession(model_bytes, sess_options=options, providers=providers)
                    used = session.get_providers()
                    label = used[0] if used else providers[0]
                    return session, label
                except Exception as exc:  # noqa: BLE001 GPU 依赖缺失/不匹配时回退
                    last_error = exc
            raise RuntimeError(f"ONNX Runtime 初始化失败：{last_error}") from last_error

        # 用内存 bytes 加载，避免 Windows 中文/Unicode 模型路径在 onnxruntime 中打开失败
        self.det_session, det_provider = create_session(det_path.read_bytes())
        self.rec_session, rec_provider = create_session(rec_path.read_bytes())
        self.provider = det_provider if det_provider == rec_provider else rec_provider
        self.device_label = (
            "GPU (PP-OCRv6-Manga ONNX)" if "CPU" not in self.provider
            else "CPU (PP-OCRv6-Manga ONNX)")
        self.det_input = self.det_session.get_inputs()[0].name
        self.rec_input = self.rec_session.get_inputs()[0].name

    def _detect(self, image: np.ndarray) -> list[np.ndarray]:
        height, width = image.shape[:2]
        ratio = min(1.0, _DETECTION_SIDE / max(height, width))
        target_h = max(32, int(round(height * ratio / 32) * 32))
        target_w = max(32, int(round(width * ratio / 32) * 32))
        resized = cv2.resize(image, (target_w, target_h))
        normalized = resized.astype(np.float32) / 255.0
        normalized = (normalized - _DETECTION_MEAN) / _DETECTION_STD
        inp = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])
        prediction = np.asarray(self.det_session.run(None, {self.det_input: inp})[0], dtype=np.float32)
        while prediction.ndim > 2:
            prediction = prediction[0]
        map_h, map_w = prediction.shape
        mask = (prediction > _DETECTION_THRESHOLD).astype(np.uint8)
        contours, _ = cv2.findContours(mask * 255, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        quads: list[np.ndarray] = []
        for contour in contours[:1000]:
            pts = contour.reshape(-1, 2)
            if pts.shape[0] < 4:
                continue
            x0 = int(np.clip(np.floor(pts[:, 0].min()), 0, map_w - 1))
            x1 = int(np.clip(np.ceil(pts[:, 0].max()), 0, map_w - 1))
            y0 = int(np.clip(np.floor(pts[:, 1].min()), 0, map_h - 1))
            y1 = int(np.clip(np.ceil(pts[:, 1].max()), 0, map_h - 1))
            score_mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
            cv2.fillPoly(score_mask, [(pts - [x0, y0]).astype(np.int32)], 1)
            score = float(cv2.mean(prediction[y0:y1 + 1, x0:x1 + 1], score_mask)[0])
            if score < _DETECTION_BOX_THRESHOLD:
                continue
            perimeter = cv2.arcLength(pts.astype(np.float32), True)
            if perimeter <= 0:
                continue
            area = cv2.contourArea(pts.astype(np.float32))
            if area <= 0:
                continue
            distance = area * _DETECTION_UNCLIP / perimeter
            try:
                import pyclipper
                offset = pyclipper.PyclipperOffset()
                offset.AddPath(pts.astype(np.float32).tolist(), pyclipper.JT_ROUND,
                               pyclipper.ET_CLOSEDPOLYGON)
                paths = offset.Execute(distance)
            except Exception:  # noqa: BLE001 没有 pyclipper 时退化为不扩张
                paths = []
            if paths:
                expanded = max(paths, key=lambda path: cv2.contourArea(np.asarray(path, np.float32)))
            else:
                expanded = pts
            rect = cv2.minAreaRect(np.asarray(expanded, np.float32).reshape(-1, 1, 2))
            points = sorted(cv2.boxPoints(rect).tolist(), key=lambda point: point[0])
            left = sorted(points[:2], key=lambda point: point[1])
            right = sorted(points[2:], key=lambda point: point[1])
            quad = np.array([left[0], right[0], right[1], left[1]], np.float32)
            if min(rect[1]) < _DETECTION_MIN_SIZE + 2:
                continue
            quad[:, 0] = np.clip(np.round(quad[:, 0] / map_w * width), 0, width - 1)
            quad[:, 1] = np.clip(np.round(quad[:, 1] / map_h * height), 0, height - 1)
            quads.append(quad)
        # 从上到下、同一行从左到右
        quads.sort(key=lambda q: (float(q[0, 1]), float(q[0, 0])))
        return quads

    def _recognition_input(self, image: np.ndarray, quad: np.ndarray) -> tuple[np.ndarray, int] | None:
        frame_h, frame_w = image.shape[:2]
        quad = _expand_recognition_quad(quad, frame_w, frame_h)
        width = round(max(float(np.linalg.norm(quad[0] - quad[1])),
                          float(np.linalg.norm(quad[2] - quad[3]))))
        height = round(max(float(np.linalg.norm(quad[0] - quad[3])),
                           float(np.linalg.norm(quad[1] - quad[2]))))
        if width < 2 or height < 2:
            return None
        target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
        transform = cv2.getPerspectiveTransform(quad.astype(np.float32), target)
        crop = cv2.warpPerspective(image, transform, (width, height), flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE)
        # 竖排文字旋转 90° 后横置识别（与官方示例一致）
        if height > width:
            crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
            height, width = width, height
        target_width = max(16, round(_RECOGNITION_HEIGHT * width / max(1, height)))
        target_width = min(target_width, 4096)
        resized = cv2.resize(crop, (target_width, _RECOGNITION_HEIGHT)).astype(np.float32) / 255.0
        normalized = (resized - 0.5) / 0.5
        return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None]), target_width

    def _recognize_one(self, image: np.ndarray, quad: np.ndarray) -> tuple[str, float]:
        prepared = self._recognition_input(image, quad)
        if prepared is None:
            return "", 0.0
        inp, _ = prepared
        logits = np.asarray(self.rec_session.run(None, {self.rec_input: inp})[0], dtype=np.float32)
        if logits.ndim == 3:
            logits = logits[0]
        if logits.ndim != 2 or logits.shape[0] == 0:
            return "", 0.0
        indices = np.argmax(logits, axis=-1)
        chars: list[str] = []
        scores: list[float] = []
        previous = -1
        # 模型通常直接输出 softmax 概率；若输出的是未归一化 logits 再做 softmax
        if logits.min() >= 0.0 and abs(float(logits.sum(axis=-1).mean()) - 1.0) < 0.05:
            probs = logits
        else:
            row_max = logits.max(axis=-1, keepdims=True)
            exp = np.exp(logits - row_max)
            probs = exp / np.maximum(exp.sum(axis=-1, keepdims=True), 1e-6)
        for position, index in enumerate(indices):
            idx = int(index)
            if idx != 0 and idx != previous:
                if idx < len(self.vocab):
                    chars.append(self.vocab[idx])
                scores.append(float(probs[position, idx]))
            previous = idx
        text = "".join(chars).strip()
        score = sum(scores) / len(scores) if scores else 0.0
        return text, score

    def _recognize_rect(self, image: np.ndarray, box: list[float]) -> tuple[str, float]:
        x1, y1, x2, y2 = box
        quad = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
        return self._recognize_one(image, quad)

    def _evaluate_split_candidate(self, image: np.ndarray,
                                  intervals: list[tuple[float, float]], horizontal: bool,
                                  x1: float, y1: float, x2: float, y2: float,
                                  frame_width: float, frame_height: float,
                                  min_piece_score: float = 0.75
                                  ) -> tuple[list[tuple[str, float, list[float]]], float] | None:
        pieces: list[tuple[str, float, list[float]]] = []
        if horizontal:
            raw_pieces: list[tuple[str, float, list[float]]] = []
            for start, end in intervals:
                if end - start < 3.0:
                    return None
                piece_box = [x1, start, x2, end]
                text, score = self._recognize_rect(image, piece_box)
                raw_pieces.append((text, score, piece_box))
            localized = _localize_horizontal_pieces(image, raw_pieces, x1, x2)
            for (old_text, old_score, old_box), (_text, _score, new_box) in zip(raw_pieces, localized):
                text, score, box = old_text, old_score, old_box
                if new_box != old_box and abs(new_box[0] - old_box[0]) + abs(new_box[2] - old_box[2]) > 2.0:
                    new_text, new_score = self._recognize_rect(image, new_box)
                    # 短行在整宽框里会被背景干扰；定位到实际墨迹区间后再识别一次
                    if new_text and new_score >= old_score - 0.02:
                        text, score, box = new_text, new_score, new_box
                if not text or score < min_piece_score:
                    return None
                pieces.append((text, score, list(box)))
        else:
            for start, end in intervals:
                if end - start < 3.0:
                    return None
                piece_box = [start, y1, end, y2]
                text, score = self._recognize_rect(image, piece_box)
                if not text or score < min_piece_score:
                    return None
                pieces.append((text, score, list(piece_box)))
        total_chars = sum(max(1, len(text)) for text, _score, _box in pieces)
        weighted = sum(score * max(1, len(text)) for text, score, _box in pieces) / max(1, total_chars)
        return pieces, weighted

    def _recognize_maybe_split(self, image: np.ndarray, quad: np.ndarray) -> list[tuple[str, float, list[float]]]:
        """识别一个检测框；多行横排或多列竖排被检测器合并成一个框时自适应拆分再识别。

        不写死固定行数/等分位置：优先按像素边缘投影找到实际的行间/列间空白带，任意
        位置、任意多行/多列都适用；投影找不到清晰空白时，再按可能的行数尝试等分兜底。
        只有拆分后每一块都有文字、置信度足够且整体加权置信度明显高于整框结果时才采用。
        """
        xs, ys = quad[:, 0], quad[:, 1]
        x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
        width, height = x2 - x1, y2 - y1
        base_text, base_score = self._recognize_one(image, quad)
        frame_width = float(image.shape[1])
        frame_height = float(image.shape[0])
        # 单行横排艺术字偶尔因上下留白过紧把浊点/引号读错（如「→『、か→が）。
        # 低置信度时在上下多留一点白再识别一次，只有置信度明显提高才替换。
        if (0.0 < base_score < 0.98 and width > height * 1.2
                and frame_height * 0.012 <= height <= frame_height * 0.06):
            pad_y = max(2.0, height * 0.11)
            retry_text, retry_score = self._recognize_rect(
                image, [x1, max(0.0, y1 - pad_y), x2, min(frame_height, y2 + pad_y)])
            if (retry_text and retry_score > base_score + 0.003
                    and 0.5 * len(base_text) <= len(retry_text) <= 2.0 * len(base_text) + 2):
                base_text, base_score = retry_text, retry_score
        results = ([(base_text, base_score, [x1, y1, x2, y2])] if base_text else [])
        vertical_box = height > width * 1.3 and width >= frame_width * 0.012
        horizontal_box = width > height * 1.2 and height >= frame_height * 0.04
        # 一个横框里若实际压着多行，整框识别有时仍能高置信读出其中一行并漏掉短行；
        # 框高相对框宽异常偏大时应尝试拆行，不能只看 base_score。
        tall_multiline_like = (horizontal_box and height > frame_height * 0.06
                               and height > width * 0.16 and len("".join(base_text.split())) >= 2)
        if (base_score < 0.92 or tall_multiline_like) and (vertical_box or horizontal_box):
            horizontal = horizontal_box and not vertical_box
            candidates = _split_candidates(
                image, x1, y1, x2, y2, horizontal, frame_width, frame_height)
            gain_needed = 0.05 if base_score >= 0.85 else 0.03
            best_pieces = None
            best_adjusted = -1.0
            tall_pieces = None
            tall_chars = -1
            tall_adjusted = -1.0
            base_chars = max(1, len("".join(base_text.split())))
            for intervals in candidates:
                evaluated = self._evaluate_split_candidate(
                    image, intervals, horizontal, x1, y1, x2, y2, frame_width, frame_height)
                if evaluated is None:
                    continue
                pieces, weighted = evaluated
                # 轻微惩罚过度碎片化，避免把一行拆成多块也拿到虚高分
                adjusted = weighted - 0.01 * (len(pieces) - 1)
                if tall_multiline_like:
                    piece_chars = sum(len("".join(text.split())) for text, _score, _box in pieces)
                    if (weighted >= 0.88 and adjusted >= 0.85
                            and piece_chars >= base_chars * 1.25):
                        if (piece_chars, adjusted, weighted) > (tall_chars, tall_adjusted, -1.0):
                            tall_pieces, tall_chars, tall_adjusted = pieces, piece_chars, adjusted
                    if weighted >= 0.985 and piece_chars >= base_chars * 1.25:
                        break
                elif adjusted > base_score + gain_needed and adjusted > best_adjusted:
                    best_pieces = pieces
                    best_adjusted = adjusted
                    # 置信度已经很高时无需再试更多切分方案，避免低置信度艺术字帧耗时翻倍
                    if weighted >= 0.985:
                        break
            if tall_multiline_like and tall_pieces is not None:
                results = tall_pieces
            elif best_pieces is not None:
                results = best_pieces
        return [item for item in results if not self._is_implausible_line(item[0], item[1], item[2])]

    @staticmethod
    def _is_implausible_line(text: str, score: float, box: list[float]) -> bool:
        """过滤低置信短文本里的背景色块/装饰条误检（平均字宽远大于字高）。"""
        compact = "".join(text.split())
        if not compact or len(compact) > _MAX_SHORT_LEN or score >= _SHORT_MAX_CONFIDENCE:
            return False
        width = box[2] - box[0]
        height = box[3] - box[1]
        if width <= 0 or height <= 0:
            return True
        return width / len(compact) > height * _MAX_SHORT_CHAR_ASPECT

    def _rescue_vertical_strips(self, image: np.ndarray,
                                recognized: list[tuple[str, float, list[float]]]
                                ) -> list[tuple[str, float, list[float]]]:
        """救回被检测器横切成多条的竖排文字块。

        竖屏/小字号多列竖排时，检测器可能把每一横排的多个竖列字符误当成一条横排
        文本（例如 v08 竖排 3 列被切成 6 条横框）。这些横框时间上同帧、水平重叠大、
        纵向间距极小，并共同组成一个偏高的矩形区域。此时把整个区域按竖排多列
        重新投影拆分识别；只有新结果置信度显著更高时才替换原横框。
        """
        if len(recognized) < 2:
            return recognized
        frame_h, frame_w = image.shape[:2]
        # 包含接近方形的底部横框（竖列末端常被检测成近方形小块）
        horizontal = [index for index, (text, _score, box) in enumerate(recognized)
                      if text and (box[2] - box[0]) > (box[3] - box[1]) * 0.75]
        if len(horizontal) < 2:
            return recognized
        parent = {index: index for index in horizontal}

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        for position, first_index in enumerate(horizontal):
            first = recognized[first_index][2]
            for second_index in horizontal[position + 1:]:
                second = recognized[second_index][2]
                overlap_x = min(first[2], second[2]) - max(first[0], second[0])
                overlap_ratio = overlap_x / max(1e-3, min(first[2] - first[0], second[2] - second[0]))
                if overlap_ratio < 0.45:
                    continue
                vertical_gap = max(second[1] - first[3], first[1] - second[3], 0.0)
                if vertical_gap > min(first[3] - first[1], second[3] - second[1]) * 0.8:
                    continue
                root_first, root_second = find(first_index), find(second_index)
                if root_first != root_second:
                    parent[root_second] = root_first

        clusters: dict[int, list[int]] = {}
        for index in horizontal:
            clusters.setdefault(find(index), []).append(index)
        used: set[int] = set()
        additions: list[tuple[str, float, list[float]]] = []
        for base_members in clusters.values():
            if not base_members or any(index in used for index in base_members):
                continue
            single_anchor = False
            if len(base_members) == 1:
                text, score, box = recognized[base_members[0]]
                box_w, box_h = box[2] - box[0], box[3] - box[1]
                # 单个近方形小块（常见于短竖列 1~2 字被横读/读坏）若紧邻已有竖列，
                # 也允许并入竖排整块重新按列识别。
                if (len(text) <= 2 and score >= 0.85 and box_w > 0
                        and 0.6 <= box_h / box_w <= 1.4):
                    single_anchor = True
                else:
                    continue
            strip_chars = sum(max(1, len(recognized[index][0])) for index in base_members)
            strip_score = sum(recognized[index][1] * max(1, len(recognized[index][0]))
                              for index in base_members) / max(1, strip_chars)
            boxes = [recognized[index][2] for index in base_members]
            x1 = min(box[0] for box in boxes)
            y1 = min(box[1] for box in boxes)
            x2 = max(box[2] for box in boxes)
            y2 = max(box[3] for box in boxes)
            members = list(base_members)
            # 竖排块常被切成“几行横条 + 下方继续的竖列框”，把紧邻且 x 重叠的竖框并入
            # 整块区域再按竖列重识别，避免只剩几条横条或只识别出长列尾部。
            changed = True
            while changed:
                changed = False
                for index, (_text, _score, box) in enumerate(recognized):
                    if index in members:
                        continue
                    box_w, box_h = box[2] - box[0], box[3] - box[1]
                    if box_h <= box_w * 1.15:
                        continue
                    overlap_x = min(box[2], x2) - max(box[0], x1)
                    min_overlap = 0.1 if single_anchor else 0.4
                    if overlap_x <= 0 or overlap_x / max(1e-3, min(box_w, x2 - x1)) < min_overlap:
                        continue
                    gap_y = max(y1 - box[3], box[1] - y2, 0.0)
                    if gap_y > max(y2 - y1, box_h) * 0.5:
                        continue
                    members.append(index)
                    x1, y1 = min(x1, box[0]), min(y1, box[1])
                    x2, y2 = max(x2, box[2]), max(y2, box[3])
                    changed = True
            union_w, union_h = x2 - x1, y2 - y1
            # 原区域必须本身偏高（真实横排多行通常整体更宽），且不是覆盖整屏的背景框
            if union_w <= 0 or union_h < union_w * 0.85 or union_h > frame_h * 0.95:
                continue
            total_chars = sum(max(1, len(recognized[index][0])) for index in members)
            average_score = sum(recognized[index][1] * max(1, len(recognized[index][0]))
                                for index in members) / max(1, total_chars)
            expanded = len(members) > len(base_members) and len(members) >= 2
            best_pieces = None
            best_score = -1.0
            best_chars = -1
            best_weighted = -1.0
            for intervals in _split_candidates(
                    image, x1, y1, x2, y2, False, float(frame_w), float(frame_h)):
                evaluated = self._evaluate_split_candidate(
                    image, intervals, False, x1, y1, x2, y2, float(frame_w), float(frame_h),
                    min_piece_score=0.70 if expanded else 0.75)
                if evaluated is None:
                    continue
                pieces, weighted = evaluated
                if len(pieces) < 2 or len(pieces) > len(members):
                    continue
                adjusted = weighted - 0.01 * (len(pieces) - 1)
                # 去重后字数：列被多切一刀时 OCR 会从相邻两刀都读出同一列文本，
                # 不能按重复字数更高去选择过度拆分。
                unique_texts: list[str] = []
                piece_chars = 0
                for text, _score, _box in pieces:
                    duplicate = False
                    for seen in unique_texts:
                        if (text in seen or seen in text
                                or SequenceMatcher(None, text, seen).ratio() >= 0.65):
                            duplicate = True
                            break
                    if not duplicate:
                        unique_texts.append(text)
                        piece_chars += len(text)
                if expanded:
                    # 整块含已有竖列框时，优先选覆盖字符最全的列拆法，避免少切一列丢掉短列
                    if (adjusted >= 0.86 and weighted >= 0.88 and
                            (piece_chars, weighted, -len(pieces)) > (best_chars, best_weighted, 0)):
                        best_pieces, best_score, best_chars, best_weighted = (
                            pieces, adjusted, piece_chars, weighted)
                else:
                    if adjusted > best_score:
                        best_pieces, best_score, best_chars, best_weighted = (
                            pieces, adjusted, piece_chars, weighted)
                    if weighted >= 0.985:
                        break
            if best_pieces is not None:
                if expanded:
                    # 横条误切成高置信乱码且与竖列框合并成整块时，比较覆盖率与每列置信度
                    covered = (best_score >= 0.86 and best_weighted >= 0.88
                               and best_chars >= total_chars * 0.7
                               and all(score >= 0.70 for _text, score, _box in best_pieces))
                    accept = covered
                else:
                    # 普通竖排横切：新置信度须明显高于原横条
                    accept = best_score >= 0.90 and best_score >= strip_score + 0.02
                if accept:
                    used.update(members)
                    additions.extend((text, score, box) for text, score, box in best_pieces
                                     if text and box[2] > box[0] and box[3] > box[1])
        if not used:
            return recognized
        combined = [item for index, item in enumerate(recognized) if index not in used] + additions
        combined.sort(key=lambda item: (item[2][1], item[2][0]))
        return combined

    def recognize(self, image: np.ndarray) -> tuple[list[str], list[float], list[list[float]]]:
        """返回与 PaddleOCR 结果兼容的 (texts, scores, boxes[x1,y1,x2,y2])。"""
        recognized: list[tuple[str, float, list[float]]] = []
        for quad in self._detect(image):
            for text, score, box in self._recognize_maybe_split(image, quad):
                if not text:
                    continue
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                recognized.append((text, score, box))
        recognized = self._rescue_vertical_strips(image, recognized)
        texts = [item[0] for item in recognized]
        scores = [item[1] for item in recognized]
        boxes = [item[2] for item in recognized]
        return texts, scores, boxes
