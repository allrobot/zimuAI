# -*- coding: utf-8 -*-
"""下载可选模型（基础分发包不含，按需下载）。

基础包已内置（无需下载）：
    画面：PP-OCRv6_medium、PP-OCRv6-Manga（体积很小，随基础包一起分发）
    语音：faster-whisper-large-v3、parakeet-tdt-0.6b-ja
本脚本只用于下载大体积可选模型：
    PP-OCRv5_server（画面：上代高精度，日文/竖排表现较好）
    parakeet-tdt-0.6b-v3（语音：英文等欧洲语言，仅 CPU）
    anime-whisper（语音：动画/游戏日语增强，GPU）
    Qwen3-ASR-0.6B（语音：通义千问，仅 CPU）

下载固定使用国内镜像 hf-mirror.com（无需也不应直连 huggingface.co）。

用法：
    双击本文件（或界面点【下载可选模型】），按提示选择要下载的模型；
    也可在命令行执行：
        runtime_asr\\python.exe download_optional_models.py --all
        runtime_asr\\python.exe download_optional_models.py --model anime-whisper

网络与错误提示：
    · 下载固定走 hf-mirror.com；若仍失败，请检查网络、尝试开启或关闭 VPN/代理；
    · 下载中断后已下载的文件会保留，重新运行可继续下载（断点续传）；
    · 磁盘空间请预留足够容量（模型解压后占用空间较大）；
    · 下载完成后回到界面点【刷新模型】即可看到新模型。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"

MIRROR_ENDPOINT = "https://hf-mirror.com"
# 必须在 import huggingface_hub 之前设置，强制所有下载都走镜像
os.environ["HF_ENDPOINT"] = MIRROR_ENDPOINT

OPTIONAL_MODELS = [
    {
        "key": "PP-OCRv5_server",
        "kind": "ocr",
        "folder": "PP-OCRv5_server",
        "sources": [
            {"repo": "PaddlePaddle/PP-OCRv5_server_det", "subdir": "det"},
            {"repo": "PaddlePaddle/PP-OCRv5_server_rec", "subdir": "rec"},
        ],
        "model_json": {
            "detection_model_name": "PP-OCRv5_server_det",
            "recognition_model_name": "PP-OCRv5_server_rec",
        },
        "size": "约 170 MB",
        "note": "画面模型：上代高精度，日文/竖排表现较好（PaddleOCR，GPU 加速）",
        "markers": ("inference.json", "inference.pdiparams"),
    },
    {
        "key": "parakeet-tdt-0.6b-v3",
        "kind": "asr",
        "folder": "parakeet-tdt-0.6b-v3",
        "repo": "nvidia/parakeet-tdt-0.6b-v3",
        "size": "约 2.5 GB",
        "note": "语音模型：英文等 25 种欧洲语言，仅 CPU（内置 torch 为 CPU 版），速度较慢",
        "markers": ("model.safetensors",),
    },
    {
        "key": "anime-whisper",
        "kind": "asr",
        "folder": "anime-whisper",
        "repo": "quantumcookie/anime-whisper-ct2",
        "size": "约 3.0 GB",
        "note": "语音模型：动画/游戏日语增强，NVIDIA GPU 加速",
        "markers": ("model.bin",),
    },
    {
        "key": "Qwen3-ASR-0.6B",
        "kind": "asr",
        "folder": "Qwen3-ASR-0.6B",
        "repo": "Qwen/Qwen3-ASR-0.6B",
        "size": "约 1.9 GB",
        "note": "语音模型：日语识别，仅 CPU（内置 torch 为 CPU 版），速度慢",
        "markers": ("model.safetensors",),
    },
]


def model_target(spec: dict) -> Path:
    return MODELS_DIR / spec["kind"] / spec["folder"]


def spec_sources(spec: dict) -> list[dict]:
    """返回 [(repo, 目标子目录)]；单仓库模型 subdir 为空。"""
    if spec.get("sources"):
        return list(spec["sources"])
    return [{"repo": spec["repo"], "subdir": ""}]


def source_target(spec: dict, source: dict) -> Path:
    target = model_target(spec)
    subdir = str(source.get("subdir", "") or "").strip("\\/")
    return target / subdir if subdir else target


def is_installed(spec: dict) -> bool:
    target = model_target(spec)
    for source in spec_sources(spec):
        folder = source_target(spec, source)
        if not all((folder / marker).is_file() for marker in spec["markers"]):
            return False
    if spec.get("model_json") and not (target / "model.json").is_file():
        return False
    return True


def describe_error(exc: BaseException, model_name: str = "") -> str:
    text = str(exc)
    lowered = text.lower()
    lines = [f"下载失败：{exc}"]
    if any(key in lowered for key in ("401", "403", "gated", "private", "unauthorized", "forbidden")):
        lines.append("原因：该模型需要授权/登录，或仓库地址已变更。请检查网络代理或参考《模型使用手册》。")
    elif any(key in lowered for key in (
            "name or service", "getaddrinfo", "timed out", "timeout", "connection",
            "maxretryerror", "ssl", "network", "proxy", "failed to establish", "remotedisconnected")):
        lines.append(
            "原因：无法连接镜像站 hf-mirror.com。请检查本机网络，尝试开启/关闭 VPN 或代理后重试。\n"
            "已下载的部分文件会保留，重新运行本脚本可断点续传。\n"
            f"镜像命令：  runtime_asr\\python.exe download_optional_models.py --model {model_name or '<模型名>'}")
    elif any(key in lowered for key in ("no space", "enospc", "disk full")):
        lines.append("原因：磁盘空间不足，请清理出足够空间后重试（注意模型解压后占用空间）。")
    else:
        lines.append("请检查网络连接后重试；已下载的文件不会丢失，脚本支持断点续传。")
    return "\n".join(lines)


def download_one(spec: dict, *, force: bool = False) -> bool:
    target = model_target(spec)
    if is_installed(spec) and not force:
        print(f"[跳过] {spec['key']} 已存在：{target}")
        return True
    os.environ["HF_ENDPOINT"] = MIRROR_ENDPOINT
    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:  # noqa: BLE001
        print(f"[错误] 缺少 huggingface_hub：{exc}")
        print("请使用程序自带的语音运行时执行本脚本：")
        print(f'  "{APP_DIR / "runtime_asr" / "python.exe"}" "{Path(__file__).name}"')
        return False
    target.mkdir(parents=True, exist_ok=True)
    print(f"\n==> 开始下载 {spec['key']}（{spec['size']}）")
    print(f"    保存到：{target}")
    print(f"    下载源（固定镜像）：{MIRROR_ENDPOINT}")
    for source in spec_sources(spec):
        folder = source_target(spec, source)
        folder.mkdir(parents=True, exist_ok=True)
        print(f"    仓库：{source['repo']} -> {folder}")
        try:
            snapshot_download(
                repo_id=source["repo"],
                local_dir=str(folder),
                allow_patterns=None,
                max_workers=4,
            )
        except KeyboardInterrupt:
            print("\n[中断] 下载已中止；已下载的部分文件会保留，下次运行可继续（断点续传）。")
            return False
        except BaseException as exc:  # noqa: BLE001
            if isinstance(exc, SystemExit):
                raise
            print("\n" + describe_error(exc, spec["key"]))
            return False
    if spec.get("model_json"):
        try:
            (target / "model.json").write_text(
                json.dumps(spec["model_json"], ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError as exc:
            print(f"[警告] 写入 model.json 失败：{exc}")
    if not is_installed(spec):
        print(f"[警告] 下载结束但未找到预期文件：{spec['markers']}，请检查仓库是否变更或网络是否中断。")
        return False
    size = sum(path.stat().st_size for path in target.rglob("*") if path.is_file())
    print(f"[完成] {spec['key']}（{size / 1024 ** 3:.2f} GB）")
    return True


def interactive_select() -> list[dict]:
    print("可选模型列表（仅大体积模型需要下载；已安装的会自动跳过）：")
    for index, spec in enumerate(OPTIONAL_MODELS, 1):
        status = "已安装" if is_installed(spec) else "未安装"
        print(f"  {index}. {spec['key']}  [{status}]  {spec['size']}")
        print(f"     {spec['note']}")
        print(f"     保存位置：models\\{spec['kind']}\\{spec['folder']}")
    print("\n提示：下载固定使用国内镜像 hf-mirror.com；若失败请检查网络，或尝试开启/关闭 VPN。")
    print("      画面模型 PP-OCRv6-Manga 与 PP-OCRv6_medium 已随基础包内置，无需下载。")
    choice = input("请输入要下载的编号（如 1,3 或 all，直接回车=下载全部未安装项）：").strip().lower()
    if not choice or choice in ("all", "全部", "*"):
        return list(OPTIONAL_MODELS)
    selected = []
    for piece in choice.replace("，", ",").split(","):
        piece = piece.strip()
        if piece.isdigit() and 1 <= int(piece) <= len(OPTIONAL_MODELS):
            selected.append(OPTIONAL_MODELS[int(piece) - 1])
    if not selected:
        print("没有选择有效编号，已取消。")
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description="下载可选模型（固定使用 hf-mirror.com 镜像）")
    parser.add_argument("--all", action="store_true", help="下载全部可选模型")
    parser.add_argument("--model", action="append", default=[], help="指定模型名，可重复或逗号分隔")
    parser.add_argument("--mirror", action="store_true", help="兼容旧参数（现在固定使用 hf-mirror.com）")
    parser.add_argument("--force", action="store_true", help="已存在也重新下载")
    parser.add_argument("--no-prompt", action="store_true", help="保留兼容参数，当前无需交互确认")
    args = parser.parse_args()
    os.environ["HF_ENDPOINT"] = MIRROR_ENDPOINT

    if args.all or args.model:
        names = [name.strip() for item in args.model for name in item.split(",") if name.strip()]
        selected = list(OPTIONAL_MODELS) if args.all else []
        for spec in OPTIONAL_MODELS:
            if spec["key"].casefold() in {name.casefold() for name in names}:
                selected.append(spec)
        unknown = [name for name in names
                   if name.casefold() not in {spec["key"].casefold() for spec in OPTIONAL_MODELS}]
        if unknown:
            print(f"[错误] 未知模型：{', '.join(unknown)}")
            print("可用模型：" + "、".join(spec["key"] for spec in OPTIONAL_MODELS))
            print("说明：PP-OCRv6-Manga 已内置在基础包中，不需要下载。")
            return 2
    else:
        selected = interactive_select()

    if not selected:
        return 0
    success = True
    for spec in selected:
        if not download_one(spec, force=args.force):
            success = False
    print("\n全部完成。请回到 AI 字幕工作台点【刷新模型】选择新模型。")
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
