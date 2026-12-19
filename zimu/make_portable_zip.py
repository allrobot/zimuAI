# -*- coding: utf-8 -*-
"""把 dist\\SubtitleStudio 打包成可直接分发的 zip（解压即用）。

用法： python make_portable_zip.py
产物： dist\\SubtitleStudio_portable.zip（含顶层 SubtitleStudio 文件夹）

优先调用系统 7-Zip（原生 C 实现快很多），没有 7-Zip 时退回 Python zipfile。
"""
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIST = HERE / "dist"
SOURCE = DIST / "SubtitleStudio"
TARGET = DIST / "SubtitleStudio_portable.zip"
SEVEN_ZIP_CANDIDATES = (
    r"C:\Program Files\7-Zip\7z.exe",
    r"C:\Program Files (x86)\7-Zip\7z.exe",
)


def find_seven_zip() -> str | None:
    for candidate in SEVEN_ZIP_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    return shutil.which("7z") or shutil.which("7zz")


def verify_archive() -> None:
    with zipfile.ZipFile(TARGET) as archive:
        names = [name.replace("\\", "/") for name in archive.namelist()]
    if "SubtitleStudio/SubtitleStudio.exe" not in names:
        raise SystemExit("[错误] zip 内缺少 SubtitleStudio/SubtitleStudio.exe")
    if any(Path(name).name == "app_config.json" for name in names):
        raise SystemExit("[错误] zip 内不应包含 app_config.json")


def zip_with_seven_zip(seven: str) -> bool:
    print(f"使用 7-Zip 压缩（{seven}）…", flush=True)
    command = [seven, "a", "-tzip", str(TARGET), "SubtitleStudio",
               "-mx=5", "-mmt=on", "-bso0", "-bsp0", "-xr!app_config.json"]
    result = subprocess.run(command, cwd=str(DIST))
    if result.returncode not in (0, 1) or not TARGET.is_file():
        print(f"  7-Zip 返回 {result.returncode}，改用 Python zipfile…", flush=True)
        return False
    return True


def zip_with_python() -> None:
    files = [path for path in SOURCE.rglob("*")
             if path.is_file() and path.name != "app_config.json"]
    total = sum(path.stat().st_size for path in files)
    print(f"共 {len(files)} 个文件，{total / 1024 ** 3:.2f} GB，开始压缩…", flush=True)
    done = 0
    last_report = 0
    with zipfile.ZipFile(TARGET, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, arcname=str(Path("SubtitleStudio") / path.relative_to(SOURCE)))
            done += path.stat().st_size
            if done - last_report >= 512 * 1024 ** 2:
                last_report = done
                print(f"  {done / 1024 ** 3:.1f}/{total / 1024 ** 3:.1f} GB", flush=True)


def main() -> None:
    if not (SOURCE / "SubtitleStudio.exe").is_file():
        raise SystemExit(f"[错误] 找不到 {SOURCE / 'SubtitleStudio.exe'}")
    if TARGET.exists():
        TARGET.unlink()

    started = time.time()
    seven = find_seven_zip()
    if not (seven and zip_with_seven_zip(seven)):
        if TARGET.exists():
            TARGET.unlink()
        zip_with_python()
    verify_archive()
    size = TARGET.stat().st_size
    print(f"\n完成：{TARGET}（{size / 1024 ** 3:.2f} GB，"
          f"耗时 {(time.time() - started) / 60:.1f} 分钟）", flush=True)


if __name__ == "__main__":
    main()
