# -*- coding: utf-8 -*-
"""把 dist\\SubtitleStudio 打包成可直接分发的 zip（解压即用）。

用法： python make_portable_zip.py
产物： dist\\SubtitleStudio_portable.zip（含顶层 SubtitleStudio 文件夹）
"""
import os
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "dist" / "SubtitleStudio"
TARGET = HERE / "dist" / "SubtitleStudio_portable.zip"


def main() -> None:
    if not (SOURCE / "SubtitleStudio.exe").is_file():
        raise SystemExit(f"[错误] 找不到 {SOURCE / 'SubtitleStudio.exe'}")
    if TARGET.exists():
        TARGET.unlink()

    files = [path for path in SOURCE.rglob("*") if path.is_file() and path.name != "app_config.json"]
    total = sum(path.stat().st_size for path in files)
    print(f"共 {len(files)} 个文件，{total / 1024 ** 3:.2f} GB，开始压缩…")

    started = time.time()
    done = 0
    last_report = 0
    with zipfile.ZipFile(TARGET, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, arcname=str(Path("SubtitleStudio") / path.relative_to(SOURCE)))
            done += path.stat().st_size
            if done - last_report >= 512 * 1024 ** 2:
                last_report = done
                elapsed = time.time() - started
                print(f"  {done / 1024 ** 3:.1f}/{total / 1024 ** 3:.1f} GB，已用 {elapsed / 60:.1f} 分钟",
                      flush=True)

    size = TARGET.stat().st_size
    print(f"\n完成：{TARGET}（{size / 1024 ** 3:.2f} GB，压缩率 {size / total * 100:.0f}%，"
          f"耗时 {(time.time() - started) / 60:.1f} 分钟）")


if __name__ == "__main__":
    main()
