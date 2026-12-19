# -*- coding: utf-8 -*-
"""创建便携识别运行时（随程序分发，目标机器无需安装 Python / CUDA 环境）。

在 zimu 文件夹下生成（源码运行与 build_exe.py 打包共用同一份运行时）：
    runtime_ocr\\python.exe     —— Python 3.11 + paddlepaddle-gpu 3.3.0（CUDA 12.6）
    runtime_ocr129\\python.exe  —— Python 3.11 + paddlepaddle-gpu 3.3.0（CUDA 12.9，适配 sm_100/120 新卡）
    runtime_asr\\python.exe     —— Python 3.13 + faster-whisper 1.2.1 + transformers 5.27.1 / torch 2.15.0（Parakeet）

CUDA 12.6 覆盖较老的 N 卡（驱动要求较低），CUDA 12.9 覆盖 Blackwell 等新卡；
界面按显卡算力自动选择用哪个 OCR 运行时。
两个 OCR 环境与 ASR 必须分开：Paddle 与 ctranslate2/torch 的 CUDA 库互相冲突。
首次执行需要联网下载约 6 GB，之后重复执行会因环境已存在而跳过。
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE
PYPI = "https://pypi.tuna.tsinghua.edu.cn/simple"
PADDLE_INDEX = "https://www.paddlepaddle.org.cn/packages/stable/cu126/"
PADDLE_INDEX_NEW = "https://www.paddlepaddle.org.cn/packages/stable/cu129/"


def run(command: list[str]) -> None:
    print(">", " ".join(command), flush=True)
    result = subprocess.run(command)
    if result.returncode != 0:
        raise SystemExit(f"[错误] 命令失败（{result.returncode}）")


def build_ocr_env(env: Path, index: str) -> str:
    """按指定 CUDA 渠道创建 OCR 运行时，返回解释器路径。"""
    if not (env / "python.exe").is_file():
        run(["conda", "create", "-p", str(env), "python=3.11", "-y"])
    python = str(env / "python.exe")
    if subprocess.run([python, "-c", "import paddleocr, onnxruntime"], capture_output=True).returncode != 0:
        run([python, "-m", "pip", "install", "--no-warn-script-location",
             "paddlepaddle-gpu==3.3.0", "-i", index, "--extra-index-url", PYPI])
        run([python, "-m", "pip", "install", "--no-warn-script-location",
             "paddleocr==3.7.0", "paddlex==3.7.2", "av==16.1.0", "onnxruntime", "-i", PYPI])
    return python


def main() -> None:
    ocr_env = OUT / "runtime_ocr"
    ocr129_env = OUT / "runtime_ocr129"
    asr_env = OUT / "runtime_asr"

    build_ocr_env(ocr_env, PADDLE_INDEX)
    build_ocr_env(ocr129_env, PADDLE_INDEX_NEW)

    if not (asr_env / "python.exe").is_file():
        run(["conda", "create", "-p", str(asr_env), "python=3.13", "-y"])
    asr_python = str(asr_env / "python.exe")
    if subprocess.run([asr_python, "-c", "import faster_whisper"], capture_output=True).returncode != 0:
        # av 固定 16.1.0：faster-whisper 1.2.1 调用了 av 17+ 已移除的 metadata_errors 参数
        # huggingface_hub 先装 1.15.0，随后安装 transformers 会自动升级（实测 2.7.0 下本地模型识别正常）
        run([asr_python, "-m", "pip", "install", "--no-warn-script-location",
             "faster-whisper==1.2.1", "av==16.1.0", "huggingface_hub==1.15.0",
             "ten-vad==1.0.6.10", "-i", PYPI])
        run([asr_python, "-m", "pip", "install", "--no-warn-script-location",
             "nvidia-cublas-cu12==12.6.4.1", "nvidia-cudnn-cu12==9.5.1.17", "-i", PYPI])
    if subprocess.run([asr_python, "-c", "import ten_vad"], capture_output=True).returncode != 0:
        run([asr_python, "-m", "pip", "install", "--no-warn-script-location",
             "ten-vad==1.0.6.10", "-i", PYPI])
    if subprocess.run([asr_python, "-c", "import torch, transformers"], capture_output=True).returncode != 0:
        # Parakeet 语音模型（nvidia/parakeet-tdt-0.6b-v3 等）依赖 transformers + torch；
        # PyPI 的 Windows torch 是 CPU 版（约 121 MB 轮子），GPU 机器也能跑，只是比 CUDA 版慢
        run([asr_python, "-m", "pip", "install", "--no-warn-script-location",
             "transformers==5.27.1", "torch==2.15.0", "-i", PYPI])

    print("\n便携运行时就绪：")
    print(" ", ocr_env, "（CUDA 12.6）")
    print(" ", ocr129_env, "（CUDA 12.9）")
    print(" ", asr_env)
    prune()


def prune() -> None:
    """去掉识别流程实际不用的体积（已用真实视频回归验证）。

    - nvidia 的 cufft / cusolver / cusparse：OCR 推理用不到（保留 cudnn、cublas）
    - runtime_asr 的 nvidia 目录：与 runtime_ocr 的 cudnn/cublas 完全一致，worker_asr 会复用
    """
    import shutil as _shutil

    ocr_nvidia = OUT / "runtime_ocr" / "Lib" / "site-packages" / "nvidia"
    for name in ("cufft", "cusolver", "cusparse"):
        target = ocr_nvidia / name
        if target.is_dir():
            _shutil.rmtree(target)
            print(f"  已移除 {target.relative_to(OUT)}")
    asr_nvidia = OUT / "runtime_asr" / "Lib" / "site-packages" / "nvidia"
    if asr_nvidia.is_dir():
        _shutil.rmtree(asr_nvidia)
        print(f"  已移除 {asr_nvidia.relative_to(OUT)}（复用 runtime_ocr 的 CUDA 库）")
    # 新卡运行时（CUDA 12.9）必须使用自己的 cuDNN 9.9 / cuBLAS 12.9，不能被 12.6 副本替代，
    # 因此只裁剪它里面用不到的 CUDA 组件，保留 cudnn / cublas / cuda_runtime
    ocr129_nvidia = OUT / "runtime_ocr129" / "Lib" / "site-packages" / "nvidia"
    for name in ("cufft", "cusolver", "cusparse", "curand"):
        target = ocr129_nvidia / name
        if target.is_dir():
            _shutil.rmtree(target)
            print(f"  已移除 {target.relative_to(OUT)}")
    for name in ("hf_xet", "pip"):
        for env in ("runtime_ocr", "runtime_ocr129"):
            target = OUT / env / "Lib" / "site-packages" / name
            if target.is_dir():
                _shutil.rmtree(target)
                print(f"  已移除 {target.relative_to(OUT)}")


if __name__ == "__main__":
    main()
