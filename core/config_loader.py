"""Centralized YAML configuration loader and frozen/source path resolver."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Any

import yaml


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def bundle_root() -> Path:
    if is_frozen() and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent.parent


def writable_root() -> Path:
    if not is_frozen():
        return Path(__file__).resolve().parent.parent
    exe_dir = Path(sys.executable).resolve().parent
    probe = exe_dir / ".mgg_write_probe"
    try:
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return exe_dir
    except OSError:
        target = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "MultimodalGazeGesture"
        target.mkdir(parents=True, exist_ok=True)
        return target


def resolve_asset_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    w = writable_root() / p
    if w.exists():
        return w
    return bundle_root() / p


def resolve_writable_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    return writable_root() / p


@dataclass
class AppConfig:
    """Typed wrapper over config.yaml."""

    raw: dict[str, Any]

    @property
    def camera(self) -> dict[str, Any]:
        return self.raw["camera"]

    @property
    def gaze(self) -> dict[str, Any]:
        return self.raw["gaze"]

    @property
    def gestures(self) -> dict[str, Any]:
        return self.raw["gestures"]

    @property
    def fusion(self) -> dict[str, Any]:
        return self.raw["fusion"]

    @property
    def actions(self) -> dict[str, Any]:
        return self.raw["actions"]

    @property
    def ui(self) -> dict[str, Any]:
        return self.raw["ui"]


def load_config(path: str | Path | None = None) -> AppConfig:
    cfg_path = Path(path) if path is not None else resolve_asset_path("config.yaml")
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return AppConfig(raw=data)
