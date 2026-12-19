# -*- coding: utf-8 -*-
"""AI 字幕工作台 —— 独立桌面程序（画面硬字幕识别 / 语音字幕识别）。

- 画面识别：复用 tools/hardsub_ocr.py（PaddleOCR），支持“默认语言”自动判定。
- 语音识别：faster-whisper（建议独立 Python 环境，避免与 Paddle 的 CUDA 库冲突）。
- 两个识别任务共用一块 GPU，同一时间只允许一个任务运行。
"""
import configparser
import ctypes
import fnmatch
import functools
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
import webbrowser
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

VIDEO_EXTENSIONS = {
    ".mp4", ".mkv", ".avi", ".mov", ".flv", ".wmv", ".webm", ".m4v",
    ".ts", ".mpg", ".mpeg", ".3gp", ".ogv", ".divx", ".rmvb", ".rm", ".m4a", ".mka",
}
SUBTITLE_EXTENSIONS = {".srt", ".ass", ".ssa", ".vtt", ".sub", ".idx", ".sup", ".smi"}
# 输出字幕格式（界面下拉框，默认 ass）
SUBTITLE_FORMATS = ("ass", "srt", "ssa", "vtt", "sub", "idx")
# 只有 ASS/SSA 支持原字幕的位置、字号与排版布局；其它格式仅保留文本与时间轴
LAYOUT_SUPPORTED_FORMATS = {"ass", "ssa"}
# 翻译字幕工具快捷入口
TRANSLATION_TOOLS = (
    ("AiNiee", "https://github.com/NEKOparapa/AiNiee"),
    ("GalTransl", "https://github.com/GalTransl/GalTransl"),
    ("LinguaGacha", "https://github.com/neavo/LinguaGacha"),
    ("DreamSavior", "https://dreamsavior.net/"),
)
# 语音选项卡：默认静音区间检测（TEN VAD 默认首选）
VAD_MODES = (
    ("TEN VAD（默认）", "ten"),
    ("Silero VAD", "silero"),
    ("能量检测", "energy"),
)
# 画面选项卡：字幕布局（默认避让原文字框）
LAYOUT_MODES = (
    ("避让原文字框（默认）", "avoid"),
    ("覆盖原文字位置", "follow"),
    ("底部居中", "bottom"),
)
# 兼容旧版 app_config.json 里保存的中文语言名
LEGACY_LANGUAGE_LABELS = {
    "默认语言": "auto", "自动": "auto", "自动检测": "auto",
    "中文": "zh", "中": "zh", "chinese": "zh",
    "英文": "en", "英语": "en", "english": "en",
    "日文": "ja", "日语": "ja", "japanese": "ja",
}
STATUS_TEXT = {
    "pending": "⚪ 待处理",
    "processing": "🔁 处理中",
    "done": "✅ 已完成",
    "empty": "❌ 空字幕",
    "skip": "跳过",
    "failed": "❌ 失败",
}
PAGE_SIZE = 15


def app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


APP_DIR = app_dir()
CONFIG_PATH = APP_DIR / "app_config.json"
CONFIG_INI_PATH = APP_DIR / "config.ini"


DEFAULT_MODEL_NAMES = {"ocr": "PP-OCRv6-Manga", "asr": "faster-whisper-large-v3"}


def _model_priority(kind: str, name: str, path: Path) -> tuple[int, str]:
    """默认模型排第一，其次其它 GPU 模型，最后 CPU/ONNX 模型。"""
    if name == DEFAULT_MODEL_NAMES.get(kind):
        return 0, name.casefold()
    if kind == "ocr":
        is_onnx_manga = (path / "det" / "manga_det.onnx").is_file() or (
            path / "rec" / "manga_rec.onnx").is_file()
        return (2 if is_onnx_manga else 1), name.casefold()
    is_whisper_gpu = (path / "model.bin").is_file()
    return (1 if is_whisper_gpu else 2), name.casefold()


def discover_models(kind: str) -> list[tuple[str, Path]]:
    """列出 models/<ocr|asr>/ 下的模型文件夹（画面模型需含 det/rec，语音模型含模型文件）。"""
    found: list[tuple[str, Path]] = []
    seen: set[str] = set()

    def add(name: str, path: Path) -> None:
        key = name.casefold()
        if key not in seen and path.is_dir():
            seen.add(key)
            found.append((name, path))

    for base in (APP_DIR, APP_DIR.parent):
        root = base / "models" / kind
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            if kind == "ocr":
                if (child / "det").is_dir() and (child / "rec").is_dir():
                    add(child.name, child)
            elif any((child / marker).is_file()
                     for marker in ("model.bin", "model.safetensors", "config.json")):
                add(child.name, child)
    # 兼容旧目录结构：models/whisper/<模型>
    if kind == "asr" and not found:
        for base in (APP_DIR, APP_DIR.parent):
            root = base / "models" / "whisper"
            if root.is_dir():
                for child in sorted(root.iterdir()):
                    if (child / "model.bin").is_file():
                        add(child.name, child)
    found.sort(key=lambda item: _model_priority(kind, item[0], item[1]))
    return found


def normalize_language_setting(value: str) -> str:
    """把 app_config.json 里旧版语言名或新语言代码统一成小写代码。"""
    text = str(value or "").strip()
    if not text:
        return "auto"
    lowered = text.casefold()
    if lowered in LEGACY_LANGUAGE_LABELS:
        return LEGACY_LANGUAGE_LABELS[lowered]
    match = re.search(r"\(([a-z0-9_]+)\)\s*$", lowered)
    if match:
        return match.group(1)
    return lowered


def load_language_config() -> tuple[dict[str, str], list[tuple[str, list[str]]]]:
    """读取 config.ini 的 [language_names] 与 [model_languages]。

    [model_languages] 键为模型文件夹名（支持 * ? 通配，不区分大小写），值为语言代码列表。
    """
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str
    try:
        if CONFIG_INI_PATH.is_file():
            parser.read(CONFIG_INI_PATH, encoding="utf-8")
    except (configparser.Error, OSError, UnicodeError):
        return {}, []
    names: dict[str, str] = {}
    if parser.has_section("language_names"):
        for key, value in parser.items("language_names"):
            code = key.strip().casefold()
            name = value.strip()
            if code and name:
                names[code] = name
    rules: list[tuple[str, list[str]]] = []
    if parser.has_section("model_languages"):
        for key, value in parser.items("model_languages"):
            pattern = key.strip().casefold()
            codes: list[str] = []
            for code in re.split(r"[,，;；\s]+", value):
                code = code.strip().casefold()
                if code and code not in codes:
                    codes.append(code)
            if pattern:
                rules.append((pattern, codes))
    return names, rules


def resolve_language_codes(kind: str, model_name: str, rules: list[tuple[str, list[str]]]) -> list[str]:
    """按模型名匹配 config.ini [model_languages]；先精确匹配，再通配，最后 * 兜底。"""
    name = (model_name or "").strip().casefold()
    if not name:
        return ["auto"]
    for pattern, codes in rules:
        if pattern.casefold() == name:
            return codes
    for pattern, codes in rules:
        if pattern != "*" and fnmatch.fnmatchcase(name, pattern.casefold()):
            return codes
    for pattern, codes in rules:
        if pattern == "*":
            return codes
    # config.ini 未配置任何规则时的保守兜底
    if kind == "ocr":
        return ["auto", "zh", "en", "ja"]
    if "parakeet" in name:
        return ["auto", "en"]
    if kind == "asr":
        return ["auto", "zh", "en", "ja"]
    return ["auto"]


def build_language_options(codes: list[str], names: dict[str, str]) -> tuple[list[str], dict[str, str]]:
    """把语言代码列表转成下拉框显示文本 -> 代码映射。

    config.ini 里写了 auto 才显示“默认语言”并排最前；只写单一语言（如日语专属模型）时只显示该语言。
    """
    labels: list[str] = []
    mapping: dict[str, str] = {}
    normalized = [code.strip().casefold() for code in codes if code.strip()]
    ordered = (["auto"] if "auto" in normalized else []) + [
        code for code in normalized if code != "auto"]
    for code in ordered:
        code = code.strip().casefold()
        if not code or code in mapping.values():
            continue
        if code == "auto":
            label = "默认语言"
        elif code in names:
            label = names[code]
        else:
            label = code
        if label in mapping:
            label = f"{label} ({code})"
        labels.append(label)
        mapping[label] = code
    return labels, mapping


def load_model_descriptions() -> list[tuple[str, str]]:
    """读取 config.ini 的 [model_descriptions]（键为模型名，支持 * ? 通配）。"""
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str
    try:
        if CONFIG_INI_PATH.is_file():
            parser.read(CONFIG_INI_PATH, encoding="utf-8")
    except (configparser.Error, OSError, UnicodeError):
        return []
    rules: list[tuple[str, str]] = []
    if parser.has_section("model_descriptions"):
        for key, value in parser.items("model_descriptions"):
            pattern = key.strip().casefold()
            description = value.strip().replace("\\n", "\n")
            if pattern and description:
                rules.append((pattern, description))
    return rules


def resolve_model_description_status(kind: str, model_name: str,
                                     rules: list[tuple[str, str]]) -> tuple[str, bool]:
    """按模型名匹配 [model_descriptions]；精确 > 通配 > * 兜底。

    返回 (说明文字, 是否在 config.ini 中显式配置)；只命中 * 兜底视为未配置。
    """
    name = (model_name or "").strip().casefold()
    if name:
        for pattern, description in rules:
            if pattern == name:
                return description, True
        for pattern, description in rules:
            if pattern != "*" and fnmatch.fnmatchcase(name, pattern):
                return description, True
    for pattern, description in rules:
        if pattern == "*":
            return description, False
    if kind == "ocr":
        return ("请在 config.ini 的 [model_languages] 配置支持语言，"
                "在 [model_descriptions] 配置本说明；模型放入 models\\ocr。"), False
    return ("请在 config.ini 的 [model_languages] 配置支持语言，"
            "在 [model_descriptions] 配置本说明；模型放入 models\\asr。"), False


def resolve_model_description(kind: str, model_name: str,
                              rules: list[tuple[str, str]]) -> str:
    """兼容旧调用：只返回说明文字。"""
    return resolve_model_description_status(kind, model_name, rules)[0]


def model_cpu_warning(kind: str, model_path: Path | None, model_name: str = "") -> str:
    """返回 CPU 运行提醒（红字显示在悬浮框顶部）；不跑 CPU 的模型返回空串。"""
    name = (model_name or "").lower()
    if kind == "ocr":
        if model_path is not None and (
                (model_path / "det" / "manga_det.onnx").is_file()
                or (model_path / "rec" / "manga_rec.onnx").is_file()):
            return "⚠ CPU 运行（较慢）"
        return ""
    if kind == "asr":
        # faster-whisper / CTranslate2（model.bin）可走 CUDA GPU；
        # transformers/torch 模型在当前内置运行时的 CPU 版 torch 上会走 CPU。
        if model_path is not None and (model_path / "model.bin").is_file():
            return ""
        if name.startswith("parakeet") or "qwen" in name:
            return "⚠ CPU 运行（较慢）"
    return ""


class HoverTooltip:
    """轻量悬浮提示框，不抢焦点、不遮挡鼠标。"""

    def __init__(self, master: tk.Misc, delay_ms: int = 0):
        self.master = master
        self.delay_ms = delay_ms
        self._after_id = None
        self.window: tk.Toplevel | None = None
        self.label: tk.Label | None = None
        self.warning_label: tk.Label | None = None
        self._pending_text = ""
        self._pending_warning = ""
        self._hide_after_id = None
        self._auto_hide_ms = 0
        self._anchor = None

    def _ensure_window(self) -> None:
        if self.window is not None:
            return
        self.window = tk.Toplevel(self.master)
        self.window.withdraw()
        self.window.overrideredirect(True)
        try:
            self.window.attributes("-topmost", True)
        except tk.TclError:
            pass
        self.warning_label = tk.Label(
            self.window, text="", justify="left", anchor="w",
            bg="#fff1f0", fg="#c00000", relief="solid", borderwidth=1,
            font=("Microsoft YaHei UI", 9, "bold"), padx=8, pady=4, wraplength=430)
        self.label = tk.Label(
            self.window, text="", justify="left", anchor="w",
            bg="#fffbe6", fg="#222222", relief="solid", borderwidth=1,
            font=("Microsoft YaHei UI", 9), padx=8, pady=6, wraplength=430)

    def show(self, text: str, warning: str = "", duration_ms: int = 0,
             anchor: tk.Widget | None = None) -> None:
        text = (text or "").strip()
        warning = (warning or "").strip()
        if not text and not warning:
            self.hide()
            return
        self._pending_text = text
        self._pending_warning = warning
        self._auto_hide_ms = max(0, int(duration_ms or 0))
        self._anchor = anchor
        if self._hide_after_id is not None:
            try:
                self.master.after_cancel(self._hide_after_id)
            except tk.TclError:
                pass
            self._hide_after_id = None
        if self.delay_ms > 0:
            self.cancel()
            self._after_id = self.master.after(self.delay_ms, self._show_now)
        else:
            self._show_now()

    def _show_now(self) -> None:
        self._after_id = None
        if not self._pending_text and not self._pending_warning:
            return
        self._ensure_window()
        if self.window is None or self.label is None or self.warning_label is None:
            return
        if self._pending_warning:
            self.warning_label.configure(text=self._pending_warning)
            if not self.warning_label.winfo_manager():
                if self.label.winfo_manager():
                    self.warning_label.pack(fill="x", before=self.label)
                else:
                    self.warning_label.pack(fill="x")
        else:
            self.warning_label.pack_forget()
        if self._pending_text:
            self.label.configure(text=self._pending_text)
            if not self.label.winfo_manager():
                self.label.pack(fill="both", expand=True)
        else:
            self.label.pack_forget()
        self.window.update_idletasks()
        width = self.window.winfo_reqwidth()
        height = self.window.winfo_reqheight()
        screen_w = self.window.winfo_screenwidth()
        screen_h = self.window.winfo_screenheight()
        anchor = self._anchor
        if anchor is not None:
            try:
                if anchor.winfo_exists():
                    pos_x = anchor.winfo_rootx()
                    pos_y = anchor.winfo_rooty() + anchor.winfo_height() + 8
                else:
                    anchor = None
            except tk.TclError:
                anchor = None
        if anchor is None:
            pointer_x = self.master.winfo_pointerx()
            pointer_y = self.master.winfo_pointery()
            pos_x = pointer_x + 18
            pos_y = pointer_y + 20
        if pos_x + width > screen_w - 8:
            pos_x = max(8, screen_w - width - 8)
        if pos_y + height > screen_h - 8:
            pos_y = max(8, pos_y - height - 24)
        self.window.geometry(f"+{int(pos_x)}+{int(pos_y)}")
        self.window.deiconify()
        try:
            self.window.lift()
        except tk.TclError:
            pass
        if self._auto_hide_ms > 0 and self._hide_after_id is None:
            self._hide_after_id = self.master.after(self._auto_hide_ms, self._auto_hide_now)

    def _auto_hide_now(self) -> None:
        self._hide_after_id = None
        self._pending_text = ""
        self._pending_warning = ""
        self._auto_hide_ms = 0
        if self.window is not None:
            try:
                self.window.withdraw()
            except tk.TclError:
                pass

    def cancel(self) -> None:
        if self._after_id is not None:
            try:
                self.master.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None

    def hide(self) -> None:
        self.cancel()
        if self._hide_after_id is not None:
            try:
                self.master.after_cancel(self._hide_after_id)
            except tk.TclError:
                pass
            self._hide_after_id = None
        self._pending_text = ""
        self._pending_warning = ""
        self._auto_hide_ms = 0
        self._anchor = None
        if self.window is not None:
            try:
                self.window.withdraw()
            except tk.TclError:
                pass


def hide_console_flag() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


def default_ffmpeg() -> str:
    bundled = APP_DIR / "bin" / "ffmpeg.exe"
    if bundled.is_file():
        return str(bundled)
    fallback = Path(r"C:\Tools\Video_Tools\ffmpeg_Tools\ffmpeg-2026-06-26-git-d66e84695b-full_build\bin\ffmpeg.exe")
    if fallback.is_file():
        return str(fallback)
    return shutil.which("ffmpeg") or ""


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    if seconds < 60:
        return f"{seconds} 秒"
    minutes, rest = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes} 分 {rest:02d} 秒"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} 小时 {minutes:02d} 分"


class AppConfig:
    """简单的 JSON 配置（ffmpeg 路径、解释器路径、上次选择的目录）。"""

    def __init__(self):
        self.data: dict = {}
        try:
            if CONFIG_PATH.is_file():
                self.data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.data = {}

    def get(self, key: str, default=""):
        return self.data.get(key, default)

    def set(self, key: str, value) -> None:
        self.data[key] = value
        try:
            CONFIG_PATH.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass


@dataclass
class Task:
    path: Path
    status: str = "pending"
    detail: str = ""
    stage: str = ""
    started_at: float = 0.0
    elapsed: float = 0.0

    @property
    def display_name(self) -> str:
        return self.path.name


def has_subtitle(video: Path) -> bool:
    """视频旁边是否已有同名同语言字幕文件（任意常见字幕格式）。"""
    for suffix in SUBTITLE_EXTENSIONS:
        if video.with_name(video.stem + suffix).exists():
            return True
    return False


def find_subtitle_file(video: Path) -> Path | None:
    for suffix in sorted(SUBTITLE_EXTENSIONS):
        candidate = video.with_name(video.stem + suffix)
        if candidate.exists():
            return candidate
    return None


class WindowsDropTarget:
    """用 Win32 API 给窗口添加拖放支持与程序级激活/失活事件（不依赖第三方库）。

    - WM_DROPFILES / WM_ACTIVATEAPP：窗口过程中只记录事件并 SetEvent 唤醒等待线程，
      不调用任何 Tcl/Tk 接口（否则在文件选择框等模态窗口消息循环里重入 Tk 会触发
      PyEval_RestoreThread 崩溃），也不使用定时器轮询。
    - 等待线程由系统事件对象唤醒后，通过 Tk 的线程安全调度把事件交回主线程处理。
    """

    WM_DROPFILES = 0x0233
    WM_ACTIVATEAPP = 0x001C
    GWLP_WNDPROC = -4
    INFINITE = 0xFFFFFFFF

    def __init__(self, toplevel: tk.Misc, on_paths, on_activate=None, on_deactivate=None):
        self.registered = False
        self._on_paths = on_paths
        self._on_activate = on_activate
        self._on_deactivate = on_deactivate
        self._toplevel = toplevel
        self._old_proc = None
        self._pending_events: list[tuple[str, object]] = []
        self._lock = threading.Lock()
        self._running = True
        self._event = None
        try:
            user32 = ctypes.windll.user32
            shell32 = ctypes.windll.shell32
            kernel32 = ctypes.windll.kernel32
            kernel32.CreateEventW.restype = wintypes.HANDLE
            kernel32.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL,
                                              wintypes.BOOL, wintypes.LPCWSTR]
            kernel32.SetEvent.argtypes = [wintypes.HANDLE]
            kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            kernel32.WaitForSingleObject.restype = wintypes.DWORD
            hwnd = user32.GetParent(toplevel.winfo_id()) or toplevel.winfo_id()
            prototype = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wintypes.HWND, ctypes.c_uint,
                                           ctypes.c_size_t, ctypes.c_ssize_t)
            user32.SetWindowLongPtrW.restype = ctypes.c_void_p
            user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, prototype]
            user32.CallWindowProcW.restype = ctypes.c_ssize_t
            user32.CallWindowProcW.argtypes = [ctypes.c_void_p, wintypes.HWND, ctypes.c_uint,
                                               ctypes.c_size_t, ctypes.c_ssize_t]
            shell32.DragQueryFileW.argtypes = [wintypes.HANDLE, wintypes.UINT,
                                               wintypes.LPWSTR, wintypes.UINT]
            shell32.DragFinish.argtypes = [wintypes.HANDLE]
            self._user32 = user32
            self._shell32 = shell32
            self._kernel32 = kernel32
            self._hwnd = hwnd
            self._event = kernel32.CreateEventW(None, False, False, None)
            if not self._event:
                raise OSError("CreateEventW failed")
            self._proc = prototype(self._handler)
            self._old_proc = user32.SetWindowLongPtrW(hwnd, self.GWLP_WNDPROC, self._proc)
            shell32.DragAcceptFiles(hwnd, True)
            self.registered = True
            threading.Thread(target=self._worker, name="WindowEventPump", daemon=True).start()
        except Exception:  # noqa: BLE001
            self.registered = False

    def _enqueue(self, kind: str, data=None) -> None:
        with self._lock:
            self._pending_events.append((kind, data))
        if self._event:
            self._kernel32.SetEvent(self._event)

    def _handler(self, hwnd, message, wparam, lparam):
        if message == self.WM_DROPFILES:
            try:
                drop = wintypes.HANDLE(wparam)
                count = self._shell32.DragQueryFileW(drop, 0xFFFFFFFF, None, 0)
                paths = []
                for position in range(count):
                    length = self._shell32.DragQueryFileW(drop, position, None, 0)
                    buffer = ctypes.create_unicode_buffer(length + 1)
                    self._shell32.DragQueryFileW(drop, position, buffer, length + 1)
                    paths.append(buffer.value)
                self._shell32.DragFinish(drop)
                if paths:
                    self._enqueue("paths", paths)
            except Exception:  # noqa: BLE001
                pass
            return 0
        result = self._user32.CallWindowProcW(self._old_proc, hwnd, message, wparam, lparam)
        if message == self.WM_ACTIVATEAPP:
            self._enqueue("activate" if wparam else "deactivate")
        return result

    def _worker(self) -> None:
        """等待系统事件对象，有窗口消息时把事件调度回 Tk 主线程。"""
        while self._running:
            if self._kernel32.WaitForSingleObject(self._event, self.INFINITE) != 0:
                break
            if not self._running:
                break
            with self._lock:
                events, self._pending_events = self._pending_events, []
            if not events:
                continue
            try:
                self._toplevel.after(0, self._deliver, events)
            except Exception:  # noqa: BLE001
                if not self._running:
                    break

    def _deliver(self, events: list[tuple[str, object]]) -> None:
        """在 Tk 主线程中按顺序处理窗口消息事件。"""
        for kind, data in events:
            if kind == "paths":
                callback, args = self._on_paths, (data,)
            elif kind == "activate":
                callback, args = self._on_activate, ()
            else:
                callback, args = self._on_deactivate, ()
            if callback is not None:
                try:
                    callback(*args)
                except Exception:  # noqa: BLE001
                    pass

    def close(self) -> None:
        self._running = False
        if self._event:
            try:
                self._kernel32.SetEvent(self._event)
            except Exception:  # noqa: BLE001
                pass


@functools.lru_cache(maxsize=1)
def gpu_compute_capability() -> tuple[int, int] | None:
    """读取显卡算力（如 8.6 / 12.0）。用 nvidia-smi，不触发 CUDA 初始化。"""
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=15,
                                creationflags=hide_console_flag())
        if result.returncode == 0:
            value = result.stdout.strip().splitlines()[0].strip().split(".")
            return int(value[0]), int(value[1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        pass
    return None


def needs_cuda129(kind: str) -> bool:
    """新架构显卡（算力 >= 10，如 RTX 50 系）需要 CUDA 12.9 版本的运行时。"""
    if kind != "ocr":
        return False
    capability = gpu_compute_capability()
    return capability is not None and capability[0] >= 10


def python_candidates(kind: str) -> list[Path]:
    """返回候选解释器（kind: ocr / asr）；优先使用随程序打包的内置运行时。"""
    home = Path.home()
    roots = [
        Path(os.environ.get("ProgramData", r"C:\ProgramData")) / "Anaconda3",
        home / "anaconda3", home / "miniconda3",
    ]
    candidates: list[Path] = []
    if kind == "ocr":
        # 老卡用 CUDA 12.6（驱动要求低），新卡用 CUDA 12.9（含 sm_100/120 内核）
        order = ("runtime_ocr129", "runtime_ocr") if needs_cuda129(kind) else ("runtime_ocr", "runtime_ocr129")
        candidates += [APP_DIR / name / "python.exe" for name in order]
    else:
        candidates.append(APP_DIR / "runtime_asr" / "python.exe")
    if kind == "ocr":
        candidates += [root / "python.exe" for root in roots]
    else:
        candidates += [root / "envs" / "python313" / "python.exe" for root in roots]
        candidates += [root / "envs" / "asr" / "python.exe" for root in roots]
        candidates += [root / "python.exe" for root in roots]
    found = shutil.which("python")
    if found:
        candidates.append(Path(found))
    if not getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable))
    unique, seen = [], set()
    for candidate in candidates:
        key = str(candidate).casefold()
        if key not in seen and candidate.is_file():
            seen.add(key)
            unique.append(candidate)
    return unique


def probe_python(executable: Path, module: str) -> bool:
    try:
        result = subprocess.run(
            [str(executable), "-c", f"import {module}"],
            capture_output=True, text=True, timeout=180,
            creationflags=hide_console_flag(),
        )
        return result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


class WorkerRunner:
    """后台线程：把待处理视频打包成一批交给工作进程（模型只加载一次），通过队列与界面通信。"""

    def __init__(self, tab: "RecognizeTab"):
        self.tab = tab
        self.thread: threading.Thread | None = None
        self.process: subprocess.Popen | None = None
        self.paused = False
        self.running = False
        self.terminated = False
        self.active_index = -1
        self.run_id = 0
        self.task_file: Path | None = None

    def start(self) -> None:
        self.paused = False
        self.terminated = False
        self.running = True
        self.run_id += 1
        self.thread = threading.Thread(target=self._loop, args=(self.run_id,), daemon=True)
        self.thread.start()

    def _kill_process_tree(self) -> None:
        """终止整个工作进程树（含 ffmpeg 等子进程），而不是只杀最外层 python。"""
        process = self.process
        if process and process.poll() is None:
            try:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)],
                               capture_output=True, creationflags=hide_console_flag(), timeout=10)
            except (OSError, subprocess.SubprocessError):
                try:
                    process.terminate()
                except OSError:
                    pass

    def pause(self) -> None:
        self.paused = True
        # 先记录当前处理项：终止进程后工作线程会把它清空
        active = self.active_index
        self.active_index = -1
        if self.thread and self.thread.is_alive():
            self._kill_process_tree()
            self.thread.join(timeout=5)
        if active >= 0:
            self.tab.post("status", active, "pending", "已暂停")

    def terminate(self) -> None:
        """终止任务并退回待处理；若线程已结束（如暂停状态），补发一次 finished 让界面解锁。"""
        self.paused = False
        self.terminated = True
        active = self.active_index
        self.active_index = -1
        alive = self.thread is not None and self.thread.is_alive()
        if alive:
            self._kill_process_tree()
            self.thread.join(timeout=5)
        if active >= 0:
            self.tab.post("status", active, "pending", "已终止")
        if not alive:
            self.tab.post("finished", self.run_id, False)

    def _loop(self, run_id: int) -> None:
        tab = self.tab
        did_work = False
        try:
            jobs = []
            for index, task in enumerate(tab.tasks):
                if task.status in ("done", "empty", "skip"):
                    continue
                if has_subtitle(task.path):
                    tab.post("status", index, "skip", "已存在字幕文件")
                    continue
                jobs.append({"index": index, "path": str(task.path)})
            if not jobs:
                tab.post("nothing")
                return
            did_work = True
            tab.post("plan", [job["index"] for job in jobs])
            handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
            try:
                json.dump(jobs, handle, ensure_ascii=False)
            finally:
                handle.close()
            self.task_file = Path(handle.name)
            problems = self._run_batch(run_id, jobs)
            for index, message in problems:
                tab.post("status", index, "failed", message)
        except Exception as exc:  # noqa: BLE001
            tab.post("fatal", f"处理线程异常：{exc}")
        finally:
            self.running = False
            self.process = None
            self.active_index = -1
            if self.task_file is not None:
                try:
                    self.task_file.unlink(missing_ok=True)
                except OSError:
                    pass
                self.task_file = None
            tab.post("finished", run_id, did_work)

    def _run_batch(self, run_id: int, jobs: list[dict]) -> list[tuple[int, str]]:
        """启动工作进程并消费事件；返回需要标记为失败的任务。"""
        tab = self.tab
        worker = APP_DIR / ("worker_ocr.py" if tab.kind == "ocr" else "worker_asr.py")
        if not worker.is_file():
            return [(job["index"], f"缺少工作进程脚本：{worker.name}") for job in jobs]
        command = [
            str(tab.python_path), "-u", str(worker),
            "--videos", str(self.task_file),
            "--lang", tab.run_language,
            "--ffmpeg", tab.run_ffmpeg,
            "--app-root", str(APP_DIR),
            "--format", tab.run_format,
            "--model", tab.run_model,
        ]
        if tab.kind == "asr":
            command += ["--vad", getattr(tab, "run_vad", "ten")]
        else:
            command += ["--layout", getattr(tab, "run_layout", "avoid")]
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        try:
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
                creationflags=hide_console_flag(), env=env,
            )
        except OSError as exc:
            return [(job["index"], f"启动识别进程失败：{exc}") for job in jobs]
        self.process = process
        pending = {job["index"] for job in jobs}
        batch_done = False
        fatal = ""
        assert process.stdout is not None
        for line in process.stdout:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            name = event.get("event", "")
            index = int(event.get("index", -1))
            if name == "video_start":
                self.active_index = index
                tab.post("status", index, "processing", "")
            elif name == "stage":
                tab.post("stage", index, str(event.get("text", "")))
            elif name == "language":
                tab.post("detail", index, f"语言：{event.get('language')}")
            elif name == "info":
                tab.post("detail", index, str(event.get("message", "")))
            elif name == "done":
                pending.discard(index)
                self.active_index = -1
                tab.post("status", index, "done", Path(str(event.get("srt", ""))).name)
            elif name == "empty":
                pending.discard(index)
                self.active_index = -1
                tab.post("status", index, "empty", str(event.get("detail", "")))
            elif name == "error":
                self.active_index = -1
                if index >= 0:
                    pending.discard(index)
                    tab.post("status", index, "failed", str(event.get("message", "")))
                else:
                    fatal = str(event.get("message", ""))
            elif name == "batch_done":
                batch_done = True
        code = process.wait()
        self.process = None
        if self.paused:
            return []
        if fatal:
            return [(index, fatal) for index in pending]
        if not batch_done:
            return [(index, f"识别进程异常退出（代码 {code}）") for index in pending]
        return []


class RecognizeTab(ttk.Frame):
    def __init__(self, master, app: "StudioApp", kind: str, title: str):
        super().__init__(master, padding=10)
        self.app = app
        self.kind = kind
        self.tasks: list[Task] = []
        self.page = 0
        self.events: "queue.Queue[tuple]" = queue.Queue()
        self.runner = WorkerRunner(self)
        self.python_path: Path | None = None
        self.python_error = ""
        self._python_cache: dict[str, Path | None] = {}
        self.run_queue: list[int] = []
        self.run_durations: list[float] = []
        self._last_tick_text = ""
        self._cpu_notified = False
        self._models_refreshing = False
        self._model_refresh_seq = 0

        self.ffmpeg_var = tk.StringVar(value=app.settings.get(f"{kind}_ffmpeg", "") or default_ffmpeg())
        # 打包版自带 ffmpeg：不再让用户填路径；仅当内置缺失（如源码运行）时才显示输入框
        self.bundled_ffmpeg = (APP_DIR / "bin" / "ffmpeg.exe").is_file()
        if self.bundled_ffmpeg:
            self.ffmpeg_var.set(str(APP_DIR / "bin" / "ffmpeg.exe"))
        saved_format = str(app.settings.get(f"{kind}_format", "ass") or "ass").lower()
        self.format_var = tk.StringVar(value=saved_format if saved_format in SUBTITLE_FORMATS else "ass")
        saved_vad = str(app.settings.get("asr_vad", "ten") or "ten")
        self.vad_var = tk.StringVar(value=next(
            (label for label, value in VAD_MODES if value == saved_vad), VAD_MODES[0][0]))
        saved_layout = str(app.settings.get("ocr_layout", "avoid") or "avoid")
        self.layout_var = tk.StringVar(value=next(
            (label for label, value in LAYOUT_MODES if value == saved_layout), LAYOUT_MODES[0][0]))
        # 模型下拉框：扫描 models/ocr 或 models/asr 下的模型文件夹
        self.models = discover_models(kind)
        model_names = [name for name, _path in self.models]
        saved_model = str(app.settings.get(f"{kind}_model", "") or "")
        self.model_var = tk.StringVar(value=saved_model if saved_model in model_names
                                      else (model_names[0] if model_names else ""))
        # 默认语言：按当前模型从 config.ini 的 [model_languages] 读取支持的语言
        self._language_names, self._model_language_rules = load_language_config()
        self._model_descriptions = load_model_descriptions()
        self._model_listbox_path = ""
        self._language_labels: dict[str, str] = {}
        self._language_values: list[str] = []
        self.language_var = tk.StringVar(value="默认语言")
        self._apply_language_options(
            normalize_language_setting(app.settings.get(f"{kind}_language", "auto")))
        # 后台线程不能直接读 Tk 变量，开始处理时在主线程快照到这些普通字段
        self.run_language = "auto"
        self.run_format = "ass"
        self.run_model = ""
        self.run_ffmpeg = ""
        self.page_var = tk.StringVar()
        self.count_var = tk.StringVar()
        self.status_var = tk.StringVar(value="就绪（可把视频或文件夹直接拖进窗口）")
        self.start_var = tk.StringVar(value="开始处理")
        # 多选：记录选中行（绝对索引）与 shift 连选锚点
        self.selection: set[int] = set()
        self.anchor = -1
        # 状态栏文字变长（多一行）时让窗口重新贴合内容，避免底部被裁掉
        self.status_var.trace_add("write", lambda *_args: self.app.schedule_fit())

        self._build_widgets(title)
        self.refresh_table()
        self.after(100, self._poll_events)
        self.after(500, self._tick)

    # ---------- 界面 ----------
    def _build_widgets(self, title: str) -> None:
        scale = self.app.dpi_scale
        # 视频名称列宽度减半，状态列保持原宽度（长状态文字自动换行）
        self.name_col_px = int(310 * scale)
        self.status_col_px = int(260 * scale)
        self.row_widgets: dict[int, tuple] = {}
        self.selected_index = -1
        self.font_normal = ("Microsoft YaHei UI", 10)
        self.font_bold = ("Microsoft YaHei UI", 10, "bold")

        ttk.Label(self, text=title, font=("Microsoft YaHei UI", 11, "bold")).grid(
            row=0, column=0, columnspan=6, sticky="w")

        if not self.bundled_ffmpeg:
            ttk.Label(self, text="ffmpeg 程序路径：").grid(row=1, column=0, sticky="w", pady=(10, 4))
            entry = ttk.Entry(self, textvariable=self.ffmpeg_var)
            entry.grid(row=1, column=1, columnspan=3, sticky="ew", pady=(10, 4))
            ttk.Button(self, text="浏览…", command=self.choose_ffmpeg).grid(row=1, column=4, padx=(6, 0), pady=(10, 4))

        row = 2 if not self.bundled_ffmpeg else 1
        pad = 10 if self.bundled_ffmpeg else 4
        # 左侧依次为列表选择、默认语言、字幕格式、模型；右侧为开始/终止与清空列表
        self.btn_folder = ttk.Button(self, text="选择文件夹", command=self.choose_folder)
        self.btn_folder.grid(row=row, column=0, sticky="w", pady=(pad, 4))
        self.btn_videos = ttk.Button(self, text="选择视频", command=self.choose_videos)
        self.btn_videos.grid(row=row, column=1, sticky="w", padx=(6, 0), pady=(pad, 4))
        self.btn_refresh = ttk.Button(self, text="刷新列表", command=self.refresh_tasks, width=10)
        self.btn_refresh.grid(row=row, column=4, sticky="e", pady=(pad, 4))
        self.btn_clear = ttk.Button(self, text="清空列表", command=self.clear_tasks, width=10)
        self.btn_clear.grid(row=row, column=5, sticky="w", padx=(6, 0), pady=(pad, 4))

        lang_row = row + 1
        ttk.Label(self, text="默认语言：").grid(row=lang_row, column=0, sticky="e", padx=(0, 4), pady=(0, 4))
        self.lang_combo = ttk.Combobox(self, textvariable=self.language_var, state="readonly", width=16,
                                       values=self._language_values)
        self.lang_combo.grid(row=lang_row, column=1, sticky="w", pady=(0, 4))
        self.lang_combo.bind("<<ComboboxSelected>>", self._on_language_selected)

        ttk.Label(self, text="默认字幕格式：").grid(row=lang_row, column=2, sticky="e", padx=(10, 2), pady=(0, 4))
        self.format_combo = ttk.Combobox(self, textvariable=self.format_var, state="readonly",
                                         width=5, values=list(SUBTITLE_FORMATS))
        self.format_combo.grid(row=lang_row, column=3, sticky="w", pady=(0, 4))
        self.format_combo.bind("<<ComboboxSelected>>", self._on_format_selected)

        self.start_button = ttk.Button(self, textvariable=self.start_var, command=self.toggle_processing, width=10)
        self.start_button.grid(row=lang_row, column=4, sticky="w", padx=(10, 0), pady=(0, 4))
        self.stop_button = ttk.Button(self, text="终止处理", command=self.terminate_processing, width=10)
        self.stop_button.grid(row=lang_row, column=5, sticky="w", padx=(6, 0), pady=(0, 4))
        self.stop_button.state(["disabled"])

        # 默认语言/格式下方：画面识别选字幕布局，语音识别选默认静音区间检测
        option_row = lang_row + 1
        if self.kind == "asr":
            ttk.Label(self, text="默认静音区间检测：").grid(
                row=option_row, column=0, sticky="e", padx=(0, 4), pady=(0, 4))
            self.vad_combo = ttk.Combobox(
                self, textvariable=self.vad_var, state="readonly", width=24,
                values=[label for label, _value in VAD_MODES])
            self.vad_combo.grid(row=option_row, column=1, columnspan=2, sticky="w", pady=(0, 4))
            self.vad_combo.bind("<<ComboboxSelected>>", lambda _e: self.app.settings.set(
                "asr_vad", next((value for label, value in VAD_MODES if label == self.vad_var.get()), "ten")))
        else:
            self.layout_label = ttk.Label(self, text="字幕布局：")
            self.layout_label.grid(row=option_row, column=0, sticky="e", padx=(0, 4), pady=(0, 4))
            self.layout_combo = ttk.Combobox(
                self, textvariable=self.layout_var, state="readonly", width=28,
                values=[label for label, _value in LAYOUT_MODES])
            self.layout_combo.grid(row=option_row, column=1, columnspan=2, sticky="w", pady=(0, 4))
            self.layout_combo.bind("<<ComboboxSelected>>", lambda _e: self.app.settings.set(
                "ocr_layout",
                next((value for label, value in LAYOUT_MODES if label == self.layout_var.get()), "avoid")))

        # 模型下拉框：列出 models/ocr 或 models/asr 下可用模型文件夹
        model_row = option_row + 1
        ttk.Label(self, text="模型：").grid(row=model_row, column=0, sticky="e", padx=(0, 4), pady=(2, 2))
        model_names = [name for name, _path in self.models]
        self.model_combo = ttk.Combobox(self, textvariable=self.model_var, state="readonly",
                                        width=24, values=model_names)
        self.model_combo.grid(row=model_row, column=1, columnspan=2, sticky="w", pady=(2, 2))
        self.model_combo.bind("<<ComboboxSelected>>", self._on_model_selected)
        self._model_tip = HoverTooltip(self, delay_ms=100)
        self._bind_model_tooltips()
        if self.kind == "ocr":
            self.after(600, self._show_ocr_model_advice)
        if not model_names:
            self.model_combo.state(["disabled"])
            self.model_var.set("未找到模型文件夹")
        model_btn_row = model_row + 1
        model_buttons = ttk.Frame(self)
        model_buttons.grid(row=model_btn_row, column=1, columnspan=3, sticky="w", pady=(2, 4))
        self.refresh_models_btn = ttk.Button(model_buttons, text="刷新模型", width=8, command=self.reload_models)
        self.refresh_models_btn.pack(side="left")
        self.model_manual_btn = ttk.Button(model_buttons, text="模型手册", width=8, command=self.open_model_manual)
        self.model_manual_btn.pack(side="left", padx=(6, 0))
        self.download_model_btn = ttk.Button(
            model_buttons, text="下载可选模型", width=11, command=self.open_optional_download)
        self.download_model_btn.pack(side="left", padx=(6, 0))
        self.restore_defaults_btn = ttk.Button(
            model_buttons, text="还原默认", width=8, command=self.restore_defaults)
        self.restore_defaults_btn.pack(side="left", padx=(6, 0))

        model_hint_row = model_btn_row + 1
        if self.kind == "ocr":
            hint = r"新增画面模型：把含 det\ 与 rec\ 的模型文件夹放入 models\ocr，再点“刷新模型”。"
        else:
            hint = r"新增语音模型：把模型文件夹放入 models\asr，再点“刷新模型”。"
        ttk.Label(self, text=hint, foreground="#666", wraplength=self.app.win_width - int(40 * scale),
                  justify="left").grid(row=model_hint_row, column=0, columnspan=6, sticky="w", pady=(0, 2))

        table_frame = ttk.Frame(self)
        table_frame.grid(row=model_hint_row + 1, column=0, columnspan=6, sticky="ew", pady=(6, 0))
        table_frame.columnconfigure(0, weight=1)

        header = tk.Frame(table_frame, bg="#e8e8e8")
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)
        header.columnconfigure(1, minsize=self.status_col_px)
        tk.Label(header, text="视频名称", font=self.font_bold, bg="#e8e8e8", anchor="w",
                 padx=6).grid(row=0, column=0, sticky="ew")
        tk.Label(header, text="状态", font=self.font_bold, bg="#e8e8e8").grid(
            row=0, column=1, sticky="ew")

        self.rows_frame = tk.Frame(table_frame)
        self.rows_frame.grid(row=1, column=0, sticky="ew")
        self.rows_frame.columnconfigure(0, weight=1)

        pager = ttk.Frame(self)
        pager.grid(row=model_hint_row + 2, column=0, columnspan=6, sticky="ew", pady=(6, 0))
        ttk.Button(pager, text="←", width=3, command=lambda: self.turn_page(-1)).pack(side="left")
        ttk.Button(pager, text="→", width=3, command=lambda: self.turn_page(1)).pack(side="left", padx=(4, 0))
        ttk.Label(pager, textvariable=self.page_var).pack(side="left", padx=(10, 6))
        ttk.Label(pager, textvariable=self.count_var).pack(side="left")
        ttk.Button(pager, text="使用说明", width=9, command=self.open_readme).pack(side="left", padx=(12, 0))
        self.translate_btn = ttk.Menubutton(pager, text="翻译字幕", width=9)
        translate_menu = tk.Menu(self.translate_btn, tearoff=False)
        for tool_name, tool_url in TRANSLATION_TOOLS:
            translate_menu.add_command(
                label=tool_name,
                command=lambda url=tool_url: webbrowser.open(url, new=2))
        self.translate_btn["menu"] = translate_menu
        self.translate_btn.pack(side="left", padx=(6, 0))
        if self.kind == "ocr":
            self._update_layout_visibility()

        # 状态栏独立一行并允许换行，避免窄窗口下把其它控件挤出去
        ttk.Label(self, textvariable=self.status_var, foreground="#555",
                  wraplength=self.app.win_width - int(40 * scale), justify="left").grid(
            row=model_hint_row + 3, column=0, columnspan=6, sticky="ew", pady=(4, 0))

        self.columnconfigure(3, weight=1)
        # 键盘操作：Delete/Backspace 移除、Ctrl+A 全选当前页、Esc 取消选择
        self.bind("<Delete>", lambda _e: self.remove_selected())
        self.bind("<BackSpace>", lambda _e: self.remove_selected())
        self.bind("<Control-a>", lambda _e: self.select_page())
        self.bind("<Escape>", lambda _e: self.clear_selection())
        self.bind("<Control-A>", lambda _e: self.select_page())

    def _set_editable(self, editable: bool) -> None:
        """运行/暂停期间锁定配置；只有终止或整批结束才恢复。"""
        state = "!disabled" if editable else "disabled"
        widgets = [self.btn_folder, self.btn_videos, self.btn_refresh, self.btn_clear, self.lang_combo,
                   self.format_combo, self.refresh_models_btn, self.download_model_btn,
                   self.restore_defaults_btn]
        for name in ("vad_combo", "layout_combo"):
            widget = getattr(self, name, None)
            if widget is not None:
                widgets.append(widget)
        for widget in widgets:
            widget.state([state])
        if editable and not self.models:
            self.model_combo.state(["disabled"])
        else:
            self.model_combo.state([state])
        self.stop_button.state(["disabled" if editable else "!disabled"])

    # ---------- 选择与右键菜单 ----------
    def _on_row_click(self, event, index: int) -> None:
        """单击选择；Ctrl 加选/取消；Shift 连续多选（与资源管理器一致）。"""
        self.focus_set()
        shift = bool(event.state & 0x0001)
        ctrl = bool(event.state & 0x0004)
        if shift and self.anchor >= 0:
            low, high = sorted((self.anchor, index))
            self.selection = set(range(low, high + 1))
        elif ctrl:
            if index in self.selection:
                self.selection.discard(index)
            else:
                self.selection.add(index)
            self.anchor = index
        else:
            self.selection = {index}
            self.anchor = index
        self._repaint_rows()

    def _repaint_rows(self) -> None:
        for idx, widgets in self.row_widgets.items():
            self._paint_row(idx, widgets)

    def clear_selection(self) -> None:
        if not self.selection:
            return
        self.selection.clear()
        self.anchor = -1
        self._repaint_rows()

    def select_page(self) -> None:
        if not self.row_widgets:
            return
        self.selection = set(self.row_widgets)
        self.anchor = min(self.selection)
        self._repaint_rows()

    def selected_indexes(self) -> list[int]:
        return sorted(index for index in self.selection if 0 <= index < len(self.tasks))

    def remove_selected(self) -> None:
        indexes = self.selected_indexes()
        if not indexes:
            return
        self.remove_tasks(indexes)

    def _paint_row(self, index: int, widgets) -> None:
        frame, name_label, status_label = widgets
        task = self.tasks[index]
        selected = index in self.selection
        bg = "#dbeafe" if selected else ("#fff7d6" if task.status == "processing" else "white")
        fg = "#b00020" if task.status == "failed" else "black"
        for widget in (frame, name_label, status_label):
            widget.configure(bg=bg)
        name_label.configure(fg=fg)
        status_label.configure(fg=fg)

    def _show_context_menu(self, event, index: int) -> None:
        self.focus_set()
        if index not in self.selection:
            self.selection = {index}
            self.anchor = index
            self._repaint_rows()
        indexes = self.selected_indexes()
        task = self.tasks[index]
        menu = tk.Menu(self, tearoff=0)
        retry_state = "disabled" if task.status in ("processing", "skip") else "normal"
        retry_label = "重跑此视频" if len(indexes) == 1 else f"重跑选中的 {len(indexes)} 个视频"
        menu.add_command(label=retry_label, state=retry_state,
                         command=lambda: self.reset_tasks(indexes))
        failed_total = sum(1 for item in self.tasks if item.status == "failed")
        menu.add_command(label=f"重跑所有失败项（{failed_total}）", state="normal" if failed_total else "disabled",
                         command=self.reset_failed)
        menu.add_separator()
        menu.add_command(label="打开字幕所在位置", command=lambda: self.open_subtitle_location(index))
        menu.add_command(label="复制失败原因", command=lambda: self.copy_reason(index),
                         state="normal" if task.detail else "disabled")
        menu.add_separator()
        remove_label = "从列表移除" if len(indexes) == 1 else f"从列表移除（{len(indexes)} 个）"
        menu.add_command(label=remove_label, command=lambda: self.remove_tasks(indexes))
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    def reset_tasks(self, indexes: list[int]) -> None:
        if self.runner.running or self.runner.paused:
            messagebox.showinfo("任务未结束", "请先点击“终止处理”，再重跑视频。")
            return
        for index in indexes:
            if 0 <= index < len(self.tasks):
                task = self.tasks[index]
                task.status = "pending"
                task.detail = ""
                task.stage = ""
                task.elapsed = 0.0
        self.refresh_table()
        self.status_var.set(f"已重置 {len(indexes)} 个视频为待处理")

    def reset_failed(self) -> None:
        indexes = [index for index, task in enumerate(self.tasks) if task.status == "failed"]
        if not indexes:
            messagebox.showinfo("没有失败项", "当前没有失败的视频。")
            return
        self.reset_tasks(indexes)

    def _sync_task_statuses(self) -> int:
        """按磁盘字幕文件同步各任务状态，返回发生变化的项数。"""
        changed = 0
        for task in self.tasks:
            exists = has_subtitle(task.path)
            if task.status in ("pending", "skip"):
                new_status = "skip" if exists else "pending"
                if new_status != task.status:
                    task.status = new_status
                    task.detail = "已存在字幕文件" if new_status == "skip" else ""
                    task.stage = ""
                    task.started_at = 0.0
                    task.elapsed = 0.0
                    changed += 1
            elif task.status == "done" and not exists:
                task.status = "pending"
                task.detail = ""
                task.stage = ""
                task.started_at = 0.0
                task.elapsed = 0.0
                changed += 1
        return changed

    def refresh_tasks(self) -> None:
        """按磁盘上是否已有同名字幕重新同步列表状态（手动删除/新增字幕后点此刷新）。"""
        if self.runner.running or self.runner.paused:
            messagebox.showinfo("任务未结束", "请先点击“终止处理”，再刷新列表。")
            return
        if not self.tasks:
            self.status_var.set("列表为空，无需刷新")
            return
        changed = self._sync_task_statuses()
        self.refresh_table()
        if changed:
            self.status_var.set(f"列表已刷新：{changed} 项状态已更新")
        else:
            self.status_var.set("列表已刷新：字幕状态与磁盘一致")

    def auto_refresh_tasks(self) -> None:
        """窗口从非活动切回时自动刷新：不弹窗，保留当前页码，页码越界时收束到末页。"""
        if self.runner.running or self.runner.paused:
            return
        if not self.tasks:
            return
        changed = self._sync_task_statuses()
        # refresh_table 保留 self.page 作为当前页；页数减少导致越界时会自动夹到最后一页
        self.refresh_table()
        if changed:
            self.status_var.set(f"列表已自动刷新：{changed} 项状态已更新")

    def open_subtitle_location(self, index: int) -> None:
        task = self.tasks[index]
        subtitle = find_subtitle_file(task.path)
        try:
            if subtitle is not None:
                subprocess.Popen(["explorer", "/select,", str(subtitle)])
            else:
                subprocess.Popen(["explorer", "/select,", str(task.path)])
        except OSError as exc:
            messagebox.showerror("无法打开", str(exc))

    def copy_reason(self, index: int) -> None:
        task = self.tasks[index]
        text = task.detail or task.stage or ""
        if not text:
            messagebox.showinfo("没有可用信息", "该视频暂无失败信息。")
            return
        self.clipboard_clear()
        self.clipboard_append(text)
        self.status_var.set("失败原因已复制到剪贴板")

    def remove_tasks(self, indexes: list[int]) -> None:
        if self.runner.running or self.runner.paused:
            messagebox.showinfo("任务未结束", "请先点击“终止处理”，再修改列表。")
            return
        for index in sorted(indexes, reverse=True):
            if 0 <= index < len(self.tasks):
                del self.tasks[index]
        self.selection.clear()
        self.anchor = -1
        self.refresh_table()
        self.status_var.set(f"已移除 {len(indexes)} 个视频")

    def clear_tasks(self) -> None:
        if self.runner.running or self.runner.paused:
            messagebox.showinfo("任务未结束", "请先点击“终止处理”，再清空列表。")
            return
        if not self.tasks:
            return
        if not messagebox.askyesno("清空列表", f"确定从列表移除全部 {len(self.tasks)} 个视频吗？\n（不会删除任何文件）"):
            return
        self.tasks.clear()
        self.selection.clear()
        self.anchor = -1
        self.page = 0
        self.refresh_table()
        self.status_var.set("列表已清空")

    def open_readme(self) -> None:
        readme = APP_DIR / "使用说明.txt"
        if readme.is_file():
            try:
                os.startfile(str(readme))  # noqa: S606
                return
            except OSError as exc:
                messagebox.showerror("无法打开说明", str(exc))
                return
        messagebox.showinfo("使用说明", "把视频或文件夹拖进窗口，选择语言后点击“开始处理”即可。")

    def open_model_manual(self) -> None:
        manual = APP_DIR / "模型使用手册.txt"
        if manual.is_file():
            try:
                os.startfile(str(manual))  # noqa: S606
                return
            except OSError as exc:
                messagebox.showerror("无法打开模型手册", str(exc))
                return
        messagebox.showinfo(
            "模型手册",
            f"模型手册文件缺失：{manual}\n\n"
            f"把模型文件夹放入 {APP_DIR / 'models' / self.kind} 后点“刷新模型”即可在下拉框选择。")

    def open_optional_download(self) -> None:
        """在新控制台窗口运行可选模型下载脚本，显示下载提示与错误信息。"""
        script = APP_DIR / "download_optional_models.py"
        if not script.is_file():
            messagebox.showinfo(
                "下载可选模型",
                f"未找到下载脚本：{script}\n\n"
                "基础包只内置常用模型；请按《模型使用手册》手动下载其它模型，"
                f"放入 {APP_DIR / 'models' / self.kind} 后点【刷新模型】。")
            return
        python = APP_DIR / "runtime_asr" / "python.exe"
        if not python.is_file():
            python = Path(sys.executable)
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["HF_ENDPOINT"] = "https://hf-mirror.com"
        try:
            subprocess.Popen(
                [str(python), str(script)], cwd=str(APP_DIR), env=env,
                creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
        except OSError as exc:
            messagebox.showerror("下载可选模型", f"启动下载脚本失败：{exc}")

    def _apply_models_snapshot(self, snapshot, current: str, manual: bool = False) -> None:
        models, language_names, rules, descriptions = snapshot
        names = [name for name, _path in models]
        changed = (models != self.models
                   or (language_names, rules, descriptions)
                   != (self._language_names, self._model_language_rules, self._model_descriptions))
        self.models = models
        self._language_names = language_names
        self._model_language_rules = rules
        self._model_descriptions = descriptions
        self.model_combo.configure(values=names)
        if names:
            self.model_combo.state(["!disabled"])
            if current not in names:
                self.model_var.set(names[0])
                self.app.settings.set(f"{self.kind}_model", names[0])
            self.refresh_language_options(reload_config=False)
            if manual:
                self.status_var.set(f"已刷新模型：{len(names)} 个（{'、'.join(names)}）")
            elif changed:
                self.status_var.set(f"模型列表已自动刷新：{len(names)} 个")
        else:
            self.model_combo.state(["disabled"])
            self.model_var.set("未找到模型文件夹")
            self.refresh_language_options(reload_config=False)
            if manual:
                self.status_var.set(
                    f"未找到模型：请把模型文件夹放入 {APP_DIR / 'models' / self.kind} 后重试")

    def reload_models(self) -> None:
        """重新扫描 models/ocr 或 models/asr，无需重启即可扩展模型下拉框。"""
        if self.runner.running or self.runner.paused:
            self.status_var.set("任务进行中，请先终止处理再刷新模型")
            return
        self._model_refresh_seq += 1
        self._models_refreshing = False
        self._hide_model_tip()
        current = self.model_var.get()
        try:
            snapshot = self._scan_models_snapshot(self.kind)
        except Exception as exc:  # noqa: BLE001
            self.status_var.set(f"刷新模型失败：{exc}")
            return
        self._apply_models_snapshot(snapshot, current, manual=True)

    @staticmethod
    def _scan_models_snapshot(kind: str) -> tuple:
        """扫描模型目录并读取语言/说明配置，返回可跨线程安全传递的普通 tuple。"""
        language_names, rules = load_language_config()
        return discover_models(kind), language_names, rules, load_model_descriptions()

    def auto_refresh_models(self) -> None:
        """窗口切回时自动刷新模型：磁盘扫描和配置读取放到后台线程，不阻塞主线程。"""
        if self.runner.running or self.runner.paused or self._models_refreshing:
            return
        self._models_refreshing = True
        self._model_refresh_seq += 1
        seq = self._model_refresh_seq
        kind = self.kind
        current = self.model_var.get()

        def worker() -> None:
            try:
                snapshot = self._scan_models_snapshot(kind)
                self.post("models_refreshed", seq, snapshot, None, current, True)
            except Exception as exc:  # noqa: BLE001
                self.post("models_refreshed", seq, None, str(exc), current, True)

        threading.Thread(target=worker, name=f"AutoRefreshModels-{kind}", daemon=True).start()

    # ---------- 选择与校验 ----------
    def _initial_dir(self) -> str:
        last = str(self.app.settings.get("last_dir", "") or "")
        return last if last and Path(last).is_dir() else str(Path.home())

    def choose_ffmpeg(self) -> None:
        path = filedialog.askopenfilename(
            title="选择 ffmpeg.exe", initialdir=self._initial_dir(),
            filetypes=[("ffmpeg", "ffmpeg.exe"), ("可执行文件", "*.exe"), ("所有文件", "*.*")])
        if path:
            self.ffmpeg_var.set(path)
            self.app.settings.set(f"{self.kind}_ffmpeg", path)
            self.validate_ffmpeg(show_ok=True)

    def validate_ffmpeg(self, show_ok: bool = False) -> bool:
        path = self.ffmpeg_var.get().strip().strip('"')
        if not path:
            messagebox.showerror("ffmpeg 路径无效", "请先选择 ffmpeg.exe 的路径。")
            return False
        executable = Path(path)
        if not executable.is_file():
            if self.bundled_ffmpeg:
                messagebox.showerror("内置 ffmpeg 缺失",
                                     f"内置文件被删除或被杀毒软件隔离：\n{path}\n\n"
                                     "请重新解压完整压缩包，或把 ffmpeg.exe 放回 bin 目录。")
            else:
                messagebox.showerror("ffmpeg 路径无效", f"找不到文件：\n{path}\n\n请选择完整版 ffmpeg.exe（需带 libx264 与 subtitles 滤镜）。")
            return False
        try:
            result = subprocess.run([path, "-hide_banner", "-version"], capture_output=True,
                                    text=True, timeout=15, creationflags=hide_console_flag())
        except (OSError, subprocess.SubprocessError) as exc:
            messagebox.showerror("ffmpeg 无法运行", f"{path}\n\n{exc}")
            return False
        if result.returncode != 0:
            messagebox.showerror("ffmpeg 无法运行", f"{path}\n\n返回码：{result.returncode}")
            return False
        if show_ok:
            self.status_var.set("ffmpeg 校验通过")
        return True

    def ffmpeg_path(self) -> str:
        if self.bundled_ffmpeg:
            return str(APP_DIR / "bin" / "ffmpeg.exe")
        return self.ffmpeg_var.get().strip().strip('"')

    def _apply_language_options(self, preferred_code: str = "auto") -> str:
        """按当前选中的模型生成“默认语言”下拉框选项，并尽量保留原语言选择。"""
        model = self.model_path() if self.models else None
        model_name = model.name if model else ""
        codes = resolve_language_codes(self.kind, model_name, self._model_language_rules)
        labels, mapping = build_language_options(codes, self._language_names)
        self._language_labels = mapping
        self._language_values = labels
        preferred = (preferred_code or "auto").strip().casefold()
        chosen_label = next((label for label, code in mapping.items() if code == preferred), None)
        if chosen_label is None:
            chosen_label = labels[0] if labels else "默认语言"
        if hasattr(self, "lang_combo"):
            self.lang_combo.configure(values=labels)
        self.language_var.set(chosen_label)
        return mapping.get(chosen_label, "auto")

    def refresh_language_options(self, reload_config: bool = False) -> None:
        if reload_config:
            self._language_names, self._model_language_rules = load_language_config()
            self._model_descriptions = load_model_descriptions()
        self._apply_language_options(self.language_code())

    # ---------- 模型下拉框悬浮说明 ----------
    def _bind_model_tooltips(self) -> None:
        self.model_combo.bind("<Enter>", self._on_model_combo_hover, add="+")
        self.model_combo.bind("<Motion>", self._on_model_combo_hover, add="+")
        self.model_combo.bind("<Leave>", self._hide_model_tip, add="+")
        self.model_combo.bind("<ButtonPress-1>", self._hide_model_tip, add="+")
        try:
            popdown = self.model_combo.tk.call("ttk::combobox::PopdownWindow", self.model_combo)
            self._model_listbox_path = f"{popdown}.f.l"
            self.model_combo.tk.call("bind", self._model_listbox_path, "<Motion>",
                                     self.register(self._on_model_option_hover))
            self.model_combo.tk.call("bind", self._model_listbox_path, "<Leave>",
                                     self.register(self._hide_model_tip))
            self.model_combo.tk.call("bind", self._model_listbox_path, "<ButtonRelease-1>",
                                     self.register(self._hide_model_tip))
        except tk.TclError:
            self._model_listbox_path = ""

    def _model_tooltip_content(self, name: str) -> tuple[str, str]:
        """返回 (悬浮说明文字, 红字警告)。未在 config.ini 写说明的模型给出填写提示。"""
        model_path = next((path for item, path in self.models if item == name), None)
        description, configured = resolve_model_description_status(
            self.kind, name, self._model_descriptions)
        if not configured:
            description = (
                f"这个模型「{name}」还没有写说明。\n"
                f"请用记事本打开 config.ini，找到 [model_descriptions]，"
                f"照已有格式加一行：\n"
                f"{name} = 这里写模型的用途和说明\n"
                f"保存后回到界面点“刷新模型”即可。")
        warning = model_cpu_warning(self.kind, model_path, name)
        return f"{name}\n{description}", warning

    def _model_tooltip_text(self, name: str) -> str:
        return self._model_tooltip_content(name)[0]

    def _show_model_tooltip(self, name: str) -> None:
        text, warning = self._model_tooltip_content(name)
        self._model_tip.show(text, warning)

    def _on_model_combo_hover(self, _event=None) -> None:
        if not getattr(self, "models", None):
            return
        if self._model_listbox_path:
            try:
                if int(self.model_combo.tk.call("winfo", "ismapped", self._model_listbox_path)):
                    return  # 下拉列表展开时，由列表选项的悬浮事件显示对应说明
            except tk.TclError:
                pass
        name = self.model_var.get()
        if name and any(name == item for item, _path in self.models):
            self._show_model_tooltip(name)

    def _on_model_option_hover(self) -> None:
        try:
            if not self._model_listbox_path or not int(
                    self.model_combo.tk.call("winfo", "ismapped", self._model_listbox_path)):
                return
            root_y = int(self.model_combo.tk.call("winfo", "rooty", self._model_listbox_path))
            index = int(self.model_combo.tk.call(
                self._model_listbox_path, "nearest", self.winfo_pointery() - root_y))
            values = self.model_combo.cget("values")
            if isinstance(values, str):
                values = self.model_combo.tk.splitlist(values)
            if 0 <= index < len(values):
                self._show_model_tooltip(str(values[index]))
            else:
                self._model_tip.hide()
        except tk.TclError:
            pass

    def _hide_model_tip(self, _event=None) -> None:
        tip = getattr(self, "_model_tip", None)
        if tip is not None:
            tip.hide()

    def _show_ocr_model_advice(self) -> None:
        """画面识别页自动弹出推荐提示几秒（只提示，不改变用户选择的模型）。"""
        tip = getattr(self, "_model_tip", None)
        combo = getattr(self, "model_combo", None)
        if tip is None or combo is None:
            return
        tip.show(
            "默认 PP-OCRv6-Manga 综合更准；要显卡加速或多语言可选 PP-OCRv6_medium",
            "", duration_ms=6000, anchor=combo)

    def _on_format_selected(self, _event=None) -> None:
        self.app.settings.set(f"{self.kind}_format", self.format_var.get())
        self._update_layout_visibility()

    def _update_layout_visibility(self) -> None:
        """SRT/VTT/SUB/IDX 不保存位置与字号：隐藏无效的“字幕布局”选项。"""
        if self.kind != "ocr" or not hasattr(self, "layout_label"):
            return
        supported = (self.format_var.get() or "ass").lower() in LAYOUT_SUPPORTED_FORMATS
        if supported:
            self.layout_label.grid()
            self.layout_combo.grid()
        else:
            self.layout_label.grid_remove()
            self.layout_combo.grid_remove()

    def restore_defaults(self) -> None:
        """一键还原当前选项卡的默认设置（不弹窗，界面内短暂提示）。"""
        if self.runner.running or self.runner.paused:
            return
        self.app.settings.set(f"{self.kind}_language", "auto")
        self.app.settings.set(f"{self.kind}_format", "ass")
        self.format_var.set("ass")
        self._update_layout_visibility()
        if self.kind == "asr":
            self.app.settings.set("asr_vad", "ten")
            self.vad_var.set(VAD_MODES[0][0])
        else:
            self.app.settings.set("ocr_layout", "avoid")
            self.layout_var.set(LAYOUT_MODES[0][0])
        default_model = DEFAULT_MODEL_NAMES.get(self.kind, "")
        if any(name == default_model for name, _path in self.models):
            self.model_var.set(default_model)
        elif self.models:
            self.model_var.set(self.models[0][0])
        if self.models and self.model_var.get() in [name for name, _path in self.models]:
            self.app.settings.set(f"{self.kind}_model", self.model_var.get())
        if not self.bundled_ffmpeg:
            ffmpeg = default_ffmpeg()
            if ffmpeg:
                self.ffmpeg_var.set(ffmpeg)
                self.app.settings.set(f"{self.kind}_ffmpeg", ffmpeg)
        self._apply_language_options("auto")
        self.app.settings.set(f"{self.kind}_language", self.language_code())
        tip = getattr(self, "_model_tip", None)
        if tip is not None:
            tip.show("已还原默认设置", "", duration_ms=2500, anchor=self.start_button)
        self.status_var.set("已还原默认设置")

    def _on_language_selected(self, _event=None) -> None:
        self.app.settings.set(f"{self.kind}_language", self.language_code())

    def _on_model_selected(self, _event=None) -> None:
        self._hide_model_tip()
        self.app.settings.set(f"{self.kind}_model", self.model_var.get())
        self.refresh_language_options()
        self.app.settings.set(f"{self.kind}_language", self.language_code())
        if self.kind == "ocr":
            self.after(120, self._show_ocr_model_advice)

    def language_code(self) -> str:
        return self._language_labels.get(self.language_var.get(), "auto")

    def model_path(self) -> Path | None:
        """界面模型下拉框选中的模型文件夹（未选择时取第一个可用模型）。"""
        selected = self.model_var.get()
        for name, path in self.models:
            if name == selected:
                return path
        return self.models[0][1] if self.models else None

    def choose_folder(self) -> None:
        folder = filedialog.askdirectory(title="选择视频所在文件夹", initialdir=self._initial_dir())
        if not folder:
            return
        self.app.settings.set("last_dir", folder)
        self.add_folder(Path(folder))

    def add_folder(self, folder: Path) -> None:
        paths = sorted(
            (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS),
            key=lambda p: p.name.casefold())
        if not paths:
            messagebox.showinfo("没有视频", f"该文件夹下没有支持的视频文件：\n{folder}")
            return
        self.add_paths(paths)

    def choose_videos(self) -> None:
        patterns = " ".join(f"*{ext}" for ext in sorted(VIDEO_EXTENSIONS))
        paths = filedialog.askopenfilenames(title="选择视频", initialdir=self._initial_dir(),
                                            filetypes=[("视频文件", patterns), ("所有文件", "*.*")])
        if paths:
            self.app.settings.set("last_dir", str(Path(paths[0]).parent))
            self.add_paths([Path(p) for p in paths])

    def add_dropped(self, raw_paths: list[str]) -> None:
        """处理拖入的文件/文件夹：文件夹展开为其中的视频，其他类型忽略。"""
        videos: list[Path] = []
        skipped = 0
        for raw in raw_paths:
            path = Path(raw)
            if path.is_dir():
                self.app.settings.set("last_dir", str(path))
                videos += [p for p in path.iterdir()
                           if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS]
            elif path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
                self.app.settings.set("last_dir", str(path.parent))
                videos.append(path)
            else:
                skipped += 1
        if not videos:
            self.status_var.set("拖入的内容里没有可识别的视频文件")
            return
        videos.sort(key=lambda p: p.name.casefold())
        added = self.add_paths(videos)
        if skipped:
            self.status_var.set(f"已添加 {added} 个视频（忽略 {skipped} 个非视频项）")

    def add_paths(self, paths: list[Path]) -> int:
        if self.runner.running or self.runner.paused:
            self.status_var.set("任务进行中，请先终止处理再添加视频")
            return 0
        existing = {str(task.path).casefold() for task in self.tasks}
        added = 0
        for path in paths:
            key = str(path.resolve()).casefold()
            if key in existing:
                continue
            existing.add(key)
            task = Task(path.resolve())
            if has_subtitle(task.path):
                task.status = "skip"
                task.detail = "已存在字幕文件"
            self.tasks.append(task)
            added += 1
        if added:
            self.refresh_table()
            self.status_var.set(f"已添加 {added} 个视频")
        return added

    # ---------- 表格 ----------
    def _pages(self) -> int:
        return max(1, (len(self.tasks) + PAGE_SIZE - 1) // PAGE_SIZE)

    def status_text(self, task: Task) -> str:
        if task.status == "processing":
            elapsed = int(time.time() - task.started_at) if task.started_at else 0
            stage = task.stage or "处理中"
            return f"🔁 {stage} · {elapsed}s"
        if task.status == "done":
            return f"✅ 已完成 · {task.elapsed:.0f}s" if task.elapsed else "✅ 已完成"
        if task.status == "empty":
            return f"❌ 空字幕 · {task.elapsed:.0f}s" if task.elapsed else "❌ 空字幕"
        if task.status == "failed":
            return "❌ 失败"
        if task.status == "skip":
            return "跳过 · 已有字幕"
        return "⚪ 待处理"

    def refresh_table(self) -> None:
        """重建当前页的行：名称自动换行，行高随内容变化，窗口高度随之调整。"""
        self.page = max(0, min(self.page, self._pages() - 1))
        for child in self.rows_frame.winfo_children():
            child.destroy()
        self.row_widgets = {}
        start = self.page * PAGE_SIZE
        visible = list(enumerate(self.tasks[start:start + PAGE_SIZE], start=start))
        if not visible:
            placeholder = tk.Label(self.rows_frame, text="把视频或文件夹拖进窗口，或点击“选择文件夹 / 选择视频”",
                                   font=self.font_normal, fg="#888", bg="white", pady=8)
            placeholder.grid(row=0, column=0, sticky="ew")
        for offset, (index, task) in enumerate(visible):
            frame = tk.Frame(self.rows_frame, bd=0, highlightthickness=0)
            frame.grid(row=offset, column=0, sticky="ew", pady=1)
            frame.columnconfigure(0, weight=1)
            frame.columnconfigure(1, minsize=self.status_col_px)
            name_label = tk.Label(frame, text=task.display_name, font=self.font_normal,
                                  anchor="w", justify="left", wraplength=self.name_col_px,
                                  padx=6, pady=2)
            name_label.grid(row=0, column=0, sticky="ew")
            status_label = tk.Label(frame, text=self.status_text(task), font=self.font_normal,
                                    anchor="center", justify="center",
                                    wraplength=self.status_col_px - 10, pady=2)
            status_label.grid(row=0, column=1, sticky="nsew")
            widgets = (frame, name_label, status_label)
            self.row_widgets[index] = widgets
            for widget in (frame, name_label, status_label):
                widget.bind("<Button-1>", lambda e, i=index: self._on_row_click(e, i))
                widget.bind("<Button-3>", lambda e, i=index: self._show_context_menu(e, i))
            self._paint_row(index, widgets)
        # 行重建后，只保留仍然存在的选中项
        valid = set(self.row_widgets)
        if self.selection - valid:
            self.selection &= valid
            self._repaint_rows()
        self.page_var.set(f"第 {self.page + 1}/{self._pages()} 页")
        self.count_var.set(f"共 {len(self.tasks)} 个视频")
        self.app.fit_height()

    def turn_page(self, delta: int) -> None:
        target = self.page + delta
        if 0 <= target < self._pages():
            self.page = target
            self.refresh_table()

    def goto_item(self, index: int) -> None:
        page = index // PAGE_SIZE
        if page != self.page:
            self.page = page
            self.refresh_table()

    # ---------- 定时刷新（耗时 / 预计剩余） ----------
    def _tick(self) -> None:
        try:
            if self.runner.running:
                text = self._progress_text()
                if text != self._last_tick_text:
                    self._last_tick_text = text
                    self.status_var.set(text)
                    # 只刷新正在处理那一行的状态文字，避免整表闪烁
                    for index, task in enumerate(self.tasks):
                        if task.status == "processing" and index in self.row_widgets:
                            self.row_widgets[index][2].configure(text=self.status_text(task))
        finally:
            self.after(500, self._tick)

    def _progress_text(self) -> str:
        active = None
        for task in self.tasks:
            if task.status == "processing":
                active = task
                break
        remaining = len(self.run_queue)
        eta = ""
        if self.run_durations and remaining:
            average = sum(self.run_durations) / len(self.run_durations)
            eta = f" · 预计剩余约 {format_duration(average * remaining)}"
        if active is not None:
            elapsed = int(time.time() - active.started_at) if active.started_at else 0
            stage = active.stage or "处理中"
            return f"正在处理：{active.path.name} · {stage} · 已用 {elapsed}s{eta}"
        if remaining:
            return f"等待中 · 剩余 {remaining} 个视频{eta}"
        return f"正在收尾…{eta}"

    # ---------- 事件 ----------
    def post(self, kind: str, *payload) -> None:
        self.events.put((kind, payload))

    def _poll_events(self) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "plan":
                    self.run_queue = list(payload[0])
                    self.run_durations = []
                elif kind == "status":
                    index, status, detail = payload
                    if 0 <= index < len(self.tasks):
                        task = self.tasks[index]
                        # 暂停回退的 pending 不能覆盖已经完成的结果（事件可能晚到）
                        if not (status == "pending" and task.status in ("done", "empty", "skip")):
                            now = time.time()
                            if status == "processing":
                                task.started_at = now
                                task.stage = ""
                            elif status in ("done", "empty", "failed") and task.started_at:
                                task.elapsed = now - task.started_at
                                self.run_durations.append(task.elapsed)
                            if status in ("done", "empty", "failed") and index in self.run_queue:
                                self.run_queue.remove(index)
                            task.status = status
                            task.detail = detail
                            if status == "processing":
                                self.goto_item(index)
                                self.status_var.set(f"正在处理：{task.path.name}")
                            elif status == "failed" and detail:
                                self.status_var.set(f"失败：{detail[:80]}")
                    self.refresh_table()
                elif kind == "stage":
                    index, text = payload
                    if 0 <= index < len(self.tasks):
                        self.tasks[index].stage = text
                elif kind == "detail":
                    index, text = payload
                    if 0 <= index < len(self.tasks):
                        self.tasks[index].detail = text
                    elif text:
                        # 全局信息（设备/CPU 兜底）：状态栏显示，并在界面内悬浮提示数秒（不弹窗）
                        self.status_var.set(text)
                        if "CPU" in text and not self._cpu_notified:
                            self._cpu_notified = True
                            tip = getattr(self, "_model_tip", None)
                            if tip is not None:
                                tip.show(text, "", duration_ms=4500, anchor=self.start_button)
                elif kind == "finished":
                    if payload and payload[0] != self.runner.run_id:
                        continue
                    did_work = bool(payload[1]) if len(payload) > 1 else True
                    paused = self.runner.paused
                    terminated = self.runner.terminated
                    self.start_button.state(["!disabled"])
                    if terminated:
                        # 终止：释放所有配置控件
                        self.start_var.set("开始处理")
                        self._set_editable(True)
                        self.status_var.set("已终止，列表与语言可以重新修改")
                    elif paused:
                        # 暂停：配置保持锁定，只能继续或终止
                        self.start_var.set("继续处理")
                        self._set_editable(False)
                        self.status_var.set("已暂停，可点“继续处理”或“终止处理”")
                    else:
                        self.start_var.set("开始处理")
                        self._set_editable(True)
                        if did_work:
                            done = sum(1 for task in self.tasks if task.status == "done")
                            empty = sum(1 for task in self.tasks if task.status == "empty")
                            failed = sum(1 for task in self.tasks if task.status == "failed")
                            skipped = sum(1 for task in self.tasks if task.status == "skip")
                            summary = f"完成 {done}，空字幕 {empty}，跳过 {skipped}，失败 {failed}"
                            self.status_var.set(f"处理结束：{summary}")
                            self.app.notify_done(self.kind, summary)
                    self.run_queue = []
                    self.refresh_table()
                    self.app.release_gpu()
                elif kind == "fatal":
                    self.status_var.set(f"错误：{payload[0][:120]}")
                    messagebox.showerror("处理失败", str(payload[0]))
                elif kind == "nothing":
                    self.start_var.set("开始处理")
                    self.start_button.state(["!disabled"])
                    self._set_editable(True)
                    self.status_var.set("没有需要处理的视频")
                    messagebox.showinfo("无需处理", "列表中的视频都已处理或已有字幕。")
                elif kind == "abort":
                    self.start_var.set("开始处理")
                    self.start_button.state(["!disabled"])
                    self._set_editable(True)
                    self.status_var.set("未开始：缺少识别环境")
                    if payload:
                        messagebox.showerror("缺少识别环境", str(payload[0]))
                elif kind == "busy":
                    self.start_var.set("开始处理")
                    self.start_button.state(["!disabled"])
                    self._set_editable(True)
                    self.status_var.set("未开始：另一个任务正在使用 GPU")
                    messagebox.showwarning(
                        "任务冲突",
                        "另一个识别任务正在运行，同一时间只能使用一块 GPU。\n请先暂停另一个任务。")
                elif kind == "start":
                    self.start_var.set("暂停处理")
                    self.start_button.state(["!disabled"])
                    self._set_editable(False)
                    self.status_var.set("开始处理…")
                    self.runner.start()
                elif kind == "models_refreshed":
                    seq, snapshot, error, current_model, auto = payload
                    if seq != self._model_refresh_seq:
                        continue
                    self._models_refreshing = False
                    if error is not None:
                        if not auto:
                            self.status_var.set(f"刷新模型失败：{error}")
                        continue
                    self._apply_models_snapshot(snapshot, current_model, manual=not auto)
        except queue.Empty:
            pass
        self.after(100, self._poll_events)

    # ---------- 处理控制 ----------
    def toggle_processing(self) -> None:
        """开始 / 暂停 / 继续。暂停不释放配置控件，只有终止或整批结束才释放。"""
        if self.runner.running:
            self.status_var.set("正在暂停…")
            self.start_button.state(["disabled"])
            self.runner.pause()
            self.start_var.set("继续处理")
            self.start_button.state(["!disabled"])
            self._set_editable(False)
            self.status_var.set("已暂停，可点“继续处理”或“终止处理”")
            return
        if not self.tasks:
            messagebox.showinfo("没有视频", "请先选择文件夹、视频，或把视频拖进窗口。")
            return
        if not self.validate_ffmpeg():
            return
        self.run_language = self.language_code()
        self.run_format = self.format_var.get() or "ass"
        self.run_vad = next(
            (value for label, value in VAD_MODES if label == self.vad_var.get()), "ten")
        self.run_layout = next(
            (value for label, value in LAYOUT_MODES if label == self.layout_var.get()), "avoid")
        selected_model = self.model_path()
        self.run_model = str(selected_model or "")
        if self.kind == "ocr":
            self.run_module = "paddleocr"
        elif selected_model is not None and not (selected_model / "model.bin").is_file():
            # Parakeet 等 transformers 模型
            self.run_module = "transformers"
        else:
            self.run_module = "faster_whisper"
        self.run_ffmpeg = self.ffmpeg_path()
        self._cpu_notified = False
        self.start_var.set("准备中…")
        self.start_button.state(["disabled"])
        self._set_editable(False)
        self.status_var.set("正在检查识别环境…")
        threading.Thread(target=self._prepare_start, daemon=True).start()

    def terminate_processing(self) -> None:
        """终止当前任务：杀掉工作进程树，并把进行中的视频退回待处理。"""
        if not self.runner.running and not self.runner.paused:
            return
        if not messagebox.askyesno("终止处理", "确定终止当前识别任务吗？\n未完成的视频会退回待处理，可修改语言后重新开始。"):
            return
        self.stop_button.state(["disabled"])
        self.start_button.state(["disabled"])
        self.status_var.set("正在终止…")
        threading.Thread(target=self._terminate_worker, daemon=True).start()

    def _terminate_worker(self) -> None:
        try:
            self.runner.terminate()
        except Exception as exc:  # noqa: BLE001
            self.post("fatal", f"终止任务失败：{exc}")

    def _prepare_start(self) -> None:
        """后台探测 Python 环境，避免首次探测时界面卡死。"""
        if not any(task.status not in ("done", "empty", "skip") for task in self.tasks):
            self.post("nothing")
            return
        python_path = self._resolve_python()
        if python_path is None:
            self.post("abort", getattr(self, "python_error", "缺少识别环境"))
            return
        if not self.app.acquire_gpu(self.kind):
            self.post("busy")
            return
        self.python_path = python_path
        self.post("start")

    def _resolve_python(self) -> Path | None:
        """定位能运行识别引擎的 Python 解释器（成功结果会缓存到配置）。"""
        module = getattr(self, "run_module", "") or (
            "paddleocr" if self.kind == "ocr" else "faster_whisper")
        cache_key = f"{self.kind}:{module}"
        cached = self._python_cache.get(cache_key)
        if cached is not None:
            return cached
        configured = self.app.settings.get(f"{self.kind}_python", "")
        candidates = []
        if configured:
            candidates.append(Path(configured))
        candidates += python_candidates(self.kind)
        for candidate in candidates:
            if probe_python(candidate, module):
                self._python_cache[cache_key] = candidate
                self.app.settings.set(f"{self.kind}_python", str(candidate))
                return candidate
        self.python_error = (
            f"未找到可用的 Python 解释器（需要能 import {module}）。\n\n"
            f"画面识别需要安装 paddleocr + paddlepaddle-gpu；\n"
            f"语音识别需要安装 faster-whisper（Parakeet / Qwen3-ASR 模型还需要 transformers + torch）。\n"
            f"安装后可在 {CONFIG_PATH.name} 中手动填写 {self.kind}_python 路径。")
        return None


class StudioApp(tk.Tk):
    BASE_WIDTH = 620  # 视频名称列按原宽度减半（310），状态列保持原宽度（260）

    def __init__(self):
        super().__init__()
        self.title("AI 字幕工作台")
        # 跟随系统缩放（Win10/11 的 100%/125%/150% 等）：先声明 Per-Monitor V2，
        # 再按真实 DPI 设置 tk scaling，字体/行高都会按比例放大，不会出现文字被切
        self.dpi_scale = self._init_scaling()
        self.win_width = int(self.BASE_WIDTH * self.dpi_scale)
        self.resizable(False, False)  # 禁止人工缩放，窗口高度只随视频列表变化
        self.settings = AppConfig()
        self.gpu_lock = threading.Lock()
        self.gpu_owner: str | None = None
        self._fit_job: str | None = None
        self._last_geom = ""

        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("TNotebook.Tab", padding=(18, 8))

        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True, padx=8, pady=8)
        self.notebook = notebook
        self.ocr_tab = RecognizeTab(notebook, self, "ocr", "字幕识别（画面）")
        self.asr_tab = RecognizeTab(notebook, self, "asr", "字幕识别（语音）")
        notebook.add(self.ocr_tab, text="字幕识别（画面）")
        notebook.add(self.asr_tab, text="字幕识别（语音）")
        notebook.bind("<<NotebookTabChanged>>", lambda _e: self.after(50, self.fit_height))

        # 窗口消息（拖放、激活/失活）由 WM_DROPFILES / WM_ACTIVATEAPP 系统消息驱动，
        # 经内部等待线程调度回 Tk 主线程处理，不使用定时器轮询
        self.drop_target = WindowsDropTarget(
            self, self._on_drop_paths,
            on_activate=self._on_app_activated, on_deactivate=self._on_app_deactivated)

        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(100, self.fit_height)

    def _init_scaling(self) -> float:
        try:
            dpi = float(self.winfo_fpixels("1i"))
        except (tk.TclError, ValueError):
            dpi = 96.0
        if dpi <= 0:
            dpi = 96.0
        self.tk.call("tk", "scaling", dpi / 72.0)
        return dpi / 96.0

    def fit_height(self) -> None:
        """窗口宽度固定，高度由当前选项卡内容决定，并始终保持在屏幕中心。"""
        try:
            self.update_idletasks()
            needed = self.notebook.winfo_reqheight() + int(16 * self.dpi_scale)
            if needed <= 1:
                return
            screen_w = self.winfo_screenwidth()
            screen_h = self.winfo_screenheight()
            x = max(0, (screen_w - self.win_width) // 2)
            y = max(0, (screen_h - needed) // 2)
            geom = f"{self.win_width}x{needed}+{x}+{y}"
            if geom != self._last_geom:
                self._last_geom = geom
                self.geometry(geom)
        except tk.TclError:
            pass

    def schedule_fit(self) -> None:
        """状态栏文字变化后重新贴合高度（做去抖，避免频繁重排）。"""
        if self._fit_job is not None:
            try:
                self.after_cancel(self._fit_job)
            except tk.TclError:
                pass
        self._fit_job = self.after(120, self._do_fit)

    def _do_fit(self) -> None:
        self._fit_job = None
        self.fit_height()

    def _unpost_all_comboboxes(self) -> None:
        for tab in (self.ocr_tab, self.asr_tab):
            for name in ("lang_combo", "format_combo", "layout_combo", "vad_combo", "model_combo"):
                combo = getattr(tab, name, None)
                if combo is None:
                    continue
                try:
                    popdown = f"{combo}.popdown"
                    if (combo.tk.call("winfo", "exists", popdown)
                            and int(combo.tk.call("winfo", "viewable", popdown))):
                        combo.tk.call("ttk::combobox::Unpost", combo)
                        hide_tip = getattr(tab, "_hide_model_tip", None)
                        if hide_tip is not None:
                            hide_tip()
                except tk.TclError:
                    pass

    def _on_app_deactivated(self) -> None:
        """窗口失活（Alt+Tab、点击其它程序）时立即收起下拉框，由 WM_ACTIVATEAPP 触发。"""
        self._unpost_all_comboboxes()

    def _on_app_activated(self) -> None:
        """窗口重新激活时自动刷新任务列表与模型列表（WM_ACTIVATEAPP 事件驱动）。"""
        try:
            for tab in (self.ocr_tab, self.asr_tab):
                tab.auto_refresh_tasks()
                tab.auto_refresh_models()
        except tk.TclError:
            pass

    def _on_drop_paths(self, paths: list[str]) -> None:
        tab = self.current_tab()
        if tab is not None:
            tab.add_dropped(paths)

    def current_tab(self) -> "RecognizeTab | None":
        try:
            current = self.notebook.select()
            return self.nametowidget(current) if current else self.ocr_tab
        except (tk.TclError, KeyError):
            return self.ocr_tab

    def notify_done(self, kind: str, summary: str) -> None:
        """处理完成提醒：声音 + 弹窗（可在 app_config.json 里设 notify_done=false 关闭）。"""
        if not self.settings.get("notify_done", True):
            return
        try:
            import winsound
            winsound.MessageBeep(winsound.MB_ICONASTERISK)
        except Exception:  # noqa: BLE001
            pass
        name = "画面" if kind == "ocr" else "语音"
        messagebox.showinfo(f"{name}字幕处理完成", f"{summary}\n\n可右键表格查看或重跑失败项。")

    def acquire_gpu(self, owner: str) -> bool:
        if self.gpu_lock.locked():
            return False
        self.gpu_lock.acquire()
        self.gpu_owner = owner
        return True

    def release_gpu(self) -> None:
        if self.gpu_owner is not None:
            self.gpu_owner = None
            try:
                self.gpu_lock.release()
            except RuntimeError:
                pass

    def on_close(self) -> None:
        pages = [self.ocr_tab, self.asr_tab]
        busy = any(tab.runner.running for tab in pages)
        if busy and not messagebox.askyesno("确认退出", "识别任务正在进行，退出会中断当前视频。确定退出吗？"):
            return
        for tab in pages:
            if tab.runner.process and tab.runner.process.poll() is None:
                tab.runner._kill_process_tree()
        self.drop_target.close()
        self.destroy()


def main() -> None:
    if sys.platform == "win32":
        try:
            # PER_MONITOR_AWARE_V2：程序跟随系统缩放（含 150% 等），而非固定按 100% 渲染
            ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except Exception:  # noqa: BLE001
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(1)
            except Exception:  # noqa: BLE001
                pass
    app = StudioApp()
    app.mainloop()


if __name__ == "__main__":
    main()
