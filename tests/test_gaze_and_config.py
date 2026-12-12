"""Tests for config.yaml, EyeTrax smoothers, CommandDispatcher, and Launcher UI."""

from __future__ import annotations

import unittest

from actions.dispatcher import CommandDispatcher
from core.config_loader import load_config, resolve_asset_path
from core.types import ActionCommand, GestureID
from gaze.gaze_worker import build_smoother
from ui.launcher import launch_control_hub


class GazeConfigAndUITests(unittest.TestCase):
    def test_config_and_models_exist(self) -> None:
        cfg = load_config()
        self.assertEqual(cfg.gaze["calibration_method"], "9p")
        self.assertEqual(cfg.gaze["buffer_delay_ms"], 0)
        self.assertEqual(cfg.actions["bindings"]["G08"], "lock_gaze_spot")
        self.assertFalse(cfg.fusion["pause_on_physical_mouse"])
        self.assertTrue(cfg.actions["dry_run"])
        self.assertTrue(resolve_asset_path(cfg.gaze["face_landmarker_model"]).exists())
        self.assertTrue(resolve_asset_path(cfg.gestures["hand_landmarker_model"]).exists())

    def test_eyetrax_smoothers_instantiate(self) -> None:
        for name in ("kalman", "kalman_ema", "kde", "noop"):
            sm = build_smoother(name, 2560, 1600, ema_alpha=0.25)
            sx, sy = sm.step(1280, 800)
            self.assertIsInstance(sx, int)
            self.assertIsInstance(sy, int)

    def test_dispatcher_dry_run_and_custom_callback(self) -> None:
        called = []
        disp = CommandDispatcher(dry_run=True)
        disp.register_callback("custom_op", lambda c: called.append(c.action_name))
        cmd = ActionCommand(gesture_id=GestureID.INDEX_PINCH_TAP, action_name="left_click", x_px=500, y_px=500)
        out = disp.dispatch(cmd)
        self.assertIn("left_click@(500,500)", out or "")
        self.assertEqual(called, [])

    def test_launcher_ui_smoke(self) -> None:
        rc = launch_control_hub(auto_close_ms=350)
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
