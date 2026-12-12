"""Standalone entrypoint for MultimodalGazeGesture.exe and python run_app.py."""

from __future__ import annotations

import multiprocessing
from pathlib import Path
import sys
import traceback

from core.config_loader import writable_root
from core.pipeline import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    try:
        raise SystemExit(main(sys.argv[1:]))
    except SystemExit:
        raise
    except Exception:
        tb = traceback.format_exc()
        log_dir = writable_root() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "startup_error.log").write_text(tb, encoding="utf-8")
        raise SystemExit(1)
