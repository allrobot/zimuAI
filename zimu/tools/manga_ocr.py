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
from pathlib import Path

import cv2
import numpy as np

_DETECTION_SIDE = 960
_DETECTION_THRESHOLD = 0.15
_DETECTION_BOX_THRESHOLD = 0.25
_DETECTION_UNCLIP = 1.4
_RECOGNITION_HEIGHT = 48
# 沿文字阅读方向给识别裁剪留一点余量：横排扩左右可找回被检测框切掉的句末句号/括号，
# 竖排扩上下可找回列尾的引号/省略号；只沿阅读方向扩，避免并排竖列互相串字。
# 横排再给上下留 5% 余量，可显著稳定小假名（ょ/よ）和边缘字符的识别。
_HORIZONTAL_EXPAND = 1.08
_HORIZONTAL_Y_EXPAND = 1.05
_VERTICAL_EXPAND = 1.03
# 低置信短文本的平均字宽若超过字高的该倍数，基本是背景色块/装饰条被误检成文字
_MAX_SHORT_CHAR_ASPECT = 1.4
_MAX_SHORT_LEN = 4
_SHORT_MAX_CONFIDENCE = 0.75
_DETECTION_MIN_SIZE = 3
_DETECTION_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_DETECTION_STD = np.array([0.229, 0.224, 0.225], np.float32)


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
        xs, ys = quad[:, 0], quad[:, 1]
        x1, x2 = float(xs.min()), float(xs.max())
        y1, y2 = float(ys.min()), float(ys.max())
        if x2 - x1 >= y2 - y1:
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            xs = cx + (xs - cx) * _HORIZONTAL_EXPAND
            ys = cy + (ys - cy) * _HORIZONTAL_Y_EXPAND
        else:
            cy = (y1 + y2) / 2.0
            ys = cy + (ys - cy) * _VERTICAL_EXPAND
        quad = np.stack([np.clip(xs, 0.0, frame_w - 1.0),
                         np.clip(ys, 0.0, frame_h - 1.0)], axis=1).astype(np.float32)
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

    def _recognize_maybe_split(self, image: np.ndarray, quad: np.ndarray) -> list[tuple[str, float, list[float]]]:
        """识别一个检测框；竖排多列被检测器合并成一个宽框时尝试按列拆开再识别。

        典型情况：PP-OCRv6-Manga 的 DB 检测把并排的两列竖排字幕连成一个矩形，
        横置识别时两列被压进同一条 48 像素高输入，输出乱码且置信度低。这里对
        偏宽的竖框分别尝试 2/3 列切分，只有识别置信度明显更高且各列都有文字时才采用。
        """
        xs, ys = quad[:, 0], quad[:, 1]
        x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
        width, height = x2 - x1, y2 - y1
        base_text, base_score = self._recognize_one(image, quad)
        results = ([(base_text, base_score, [x1, y1, x2, y2])] if base_text else [])
        frame_width = float(image.shape[1])
        if height > width * 2.0 and width >= frame_width * 0.065:
            best = None
            best_score = base_score
            for columns in (2, 3):
                piece_width = width / columns
                if piece_width < frame_width * 0.025:
                    continue
                pieces: list[tuple[str, float, list[float]]] = []
                for index in range(columns):
                    px1 = x1 + piece_width * index
                    px2 = x1 + piece_width * (index + 1)
                    piece_box = [px1, y1, px2, y2]
                    text, score = self._recognize_rect(image, piece_box)
                    if not text:
                        pieces = []
                        break
                    pieces.append((text, score, piece_box))
                if not pieces:
                    continue
                total_chars = sum(max(1, len(text)) for text, _score, _box in pieces)
                weighted = sum(score * max(1, len(text)) for text, score, _box in pieces) / max(1, total_chars)
                gain_needed = 0.08 if base_score >= 0.85 else 0.03
                if weighted > best_score + gain_needed:
                    best = pieces
                    best_score = weighted
            if best is not None:
                results = best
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

    def recognize(self, image: np.ndarray) -> tuple[list[str], list[float], list[list[float]]]:
        """返回与 PaddleOCR 结果兼容的 (texts, scores, boxes[x1,y1,x2,y2])。"""
        texts: list[str] = []
        scores: list[float] = []
        boxes: list[list[float]] = []
        for quad in self._detect(image):
            for text, score, box in self._recognize_maybe_split(image, quad):
                if not text:
                    continue
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                texts.append(text)
                scores.append(score)
                boxes.append(box)
        return texts, scores, boxes
