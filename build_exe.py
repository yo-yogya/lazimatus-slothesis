"""Build standalone LazimatusSlothesis.exe with PyInstaller + bundled config/models."""

from __future__ import annotations

import os
from pathlib import Path
import sys

from PIL import Image, ImageDraw
import PyInstaller.__main__ as pyinstaller_main
import PyInstaller.archive.writers as pyi_writers
import PyInstaller.building.utils as pyi_utils

ROOT = Path(__file__).resolve().parent
ICON_PATH = ROOT / "assets" / "app_icon.ico"


def generate_icon(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([12, 12, 244, 244], radius=48, fill=(11, 17, 32, 255), outline=(56, 189, 248, 255), width=8)
    d.arc([40, 68, 216, 188], start=195, end=345, fill=(56, 189, 248, 255), width=10)
    d.arc([40, 68, 216, 188], start=15, end=165, fill=(56, 189, 248, 255), width=10)
    d.ellipse([96, 96, 160, 160], outline=(34, 197, 94, 255), width=8)
    d.ellipse([116, 116, 140, 140], fill=(248, 250, 252, 255))
    img.save(path, format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])


def build() -> int:
    generate_icon(ICON_PATH)

    # Work around CPython 3.12.0 CodeType.replace() bug affecting scipy.stats._distn_infrastructure
    if sys.version_info[:3] == (3, 12, 0):
        pyi_utils.replace_filename_in_code_object = lambda co, fn: co
        pyi_writers.replace_filename_in_code_object = lambda co, fn: co

    os.chdir(ROOT)
    args = [
        "--noconfirm",
        "--clean",
        "--windowed",
        "--onefile",
        "--name",
        "LazimatusSlothesis",
        "--distpath",
        str(ROOT),
        "--workpath",
        str(ROOT / "build"),
        "--specpath",
        str(ROOT),
        "--icon",
        str(ICON_PATH),
        "--add-data",
        f"{ROOT / 'assets' / 'app_icon.ico'};assets",
        "--add-data",
        f"{ROOT / 'config.yaml'};.",
        "--add-data",
        f"{ROOT / 'models' / 'hand_landmarker.task'};models",
        "--add-data",
        f"{ROOT / 'models' / 'face_landmarker.task'};models",
        "--collect-all",
        "mediapipe",
        "--collect-all",
        "eyetrax",
        str(ROOT / "run_app.py"),
    ]
    print("Running PyInstaller with:", " ".join(args))
    pyinstaller_main.run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(build())
