"""Unit tests for GazeStabilizer (circular-shake 1s avg, saccade breakout, pre-blink drop, OneEuro)."""

from __future__ import annotations

import math
import random
import unittest

import numpy as np

from actions.dispatcher import CommandDispatcher, PhysicalMouseGuard, _USER32, get_cursor_pos
from gaze.stabilizer import GazeStabilizer, StabilizerConfig
from ui.screen_overlay import ScreenGazeOverlay


class GazeStabilizerTests(unittest.TestCase):
    def test_circular_shake_stays_locked_on_1s_average(self) -> None:
        stab = GazeStabilizer(2560, 1600, StabilizerConfig(mode="fixation_cluster", buffer_delay_ms=100.0, window_sec=1.0))
        cx, cy = 1000.0, 600.0
        outputs = []
        t = 0.0
        for i in range(60):  # 2.0 s @ 30 Hz rotating around a 75px radius circle + noise
            t += 1.0 / 30.0
            ang = i * 0.65
            rx = cx + 75.0 * math.cos(ang)
            ry = cy + 75.0 * math.sin(ang)
            s = stab.update(rx, ry, 1.0, t, is_blinking=False)
            if i >= 15:
                outputs.append((s.gaze_x, s.gaze_y))

        self.assertTrue(stab.is_shaking_locked)
        std_x = float(np.std([p[0] for p in outputs]))
        std_y = float(np.std([p[1] for p in outputs]))
        mean_err = math.hypot(float(np.mean([p[0] for p in outputs])) - cx, float(np.mean([p[1] for p in outputs])) - cy)
        self.assertLess(std_x, 12.0)
        self.assertLess(std_y, 12.0)
        self.assertLess(mean_err, 15.0)

    def test_saccade_breaks_fixation_quickly_via_lookahead(self) -> None:
        stab = GazeStabilizer(2560, 1600, StabilizerConfig(mode="fixation_cluster", buffer_delay_ms=100.0, saccade_confirm_frames=3))
        t = 0.0
        for i in range(25):
            t += 1.0 / 30.0
            stab.update(700.0 + (i % 3) * 5.0, 400.0, 1.0, t, is_blinking=False)

        # Jump across screen to (2050, 1150) for 4 frames (~133ms)
        last = None
        for _ in range(4):
            t += 1.0 / 30.0
            last = stab.update(2050.0, 1150.0, 1.0, t, is_blinking=False)
        assert last is not None
        self.assertAlmostEqual(last.gaze_x, 2050.0, delta=25.0)
        self.assertAlmostEqual(last.gaze_y, 1150.0, delta=25.0)

    def test_pre_blink_spike_is_retroactively_discarded(self) -> None:
        stab = GazeStabilizer(2560, 1600, StabilizerConfig(mode="fixation_cluster", buffer_delay_ms=100.0, pre_blink_discard_ms=100.0))
        t = 0.0
        for _ in range(20):
            t += 1.0 / 30.0
            stab.update(1280.0, 700.0, 1.0, t, is_blinking=False)

        # 2 frames before blink, eyelid closure causes huge downward spike
        t += 1.0 / 30.0
        stab.update(1280.0, 1450.0, 1.0, t, is_blinking=False)
        t += 1.0 / 30.0
        stab.update(1280.0, 1500.0, 1.0, t, is_blinking=False)
        # Blink detected on next frame -> retroactively discards the pre-blink spikes
        t += 1.0 / 30.0
        s_blink = stab.update(1280.0, 1550.0, 0.2, t, is_blinking=True)
        self.assertAlmostEqual(s_blink.gaze_y, 700.0, delta=20.0)

        # After blink ends, buffer has no 1450/1500 artifacts left
        t += 0.20
        s_after = stab.update(1285.0, 705.0, 1.0, t, is_blinking=False)
        self.assertAlmostEqual(s_after.gaze_y, 702.0, delta=20.0)

    def test_one_euro_stabilizer_and_cursor_guard(self) -> None:
        rng = random.Random(11)
        stab = GazeStabilizer(2560, 1600, StabilizerConfig(mode="one_euro", one_euro_min_cutoff=0.45, one_euro_beta=0.0012))
        raw = [1200.0 + rng.gauss(0.0, 45.0) for _ in range(50)]
        out = [stab.update(x, 800.0, 1.0, i * 0.033, False).gaze_x for i, x in enumerate(raw)]
        self.assertLess(float(np.std(out[15:])), float(np.std(raw[15:])) * 0.35)

        disp = CommandDispatcher(dry_run=True)
        self.assertFalse(disp.move_cursor(500, 500))

        guard = PhysicalMouseGuard(pause_sec=1.5)
        guard.start()
        try:
            self.assertTrue(guard._hook_active)
            # Verify 64-bit LPARAM CallNextHookEx never raises OverflowError
            _ = _USER32.CallNextHookEx(None, 0, 0x0200, 0x00000083F2A1F400)
            self.assertEqual(guard._hook_errors, 0)
            self.assertIsInstance(guard.poll(100.0), bool)
            self.assertIsInstance(guard.is_moving(100.0), bool)
        finally:
            guard.stop()

        # Verify live SendInput move does not falsely trigger PhysicalMouseGuard or raise hook errors
        guard2 = PhysicalMouseGuard(pause_sec=1.5)
        guard2.start()
        try:
            ox, oy = get_cursor_pos()
            disp_live = CommandDispatcher(dry_run=False, backend="win32")
            disp_live.move_cursor(ox + 1, oy + 1, min_delta_px=1)
            import time as _t
            _t.sleep(0.05)
            self.assertEqual(guard2._hook_errors, 0)
            self.assertFalse(guard2.is_moving(_t.perf_counter()))
            disp_live.move_cursor(ox, oy, min_delta_px=1)
        finally:
            guard2.stop()

    def test_zero_intentional_latency_defaults(self) -> None:
        cfg = StabilizerConfig()
        self.assertEqual(cfg.mode, "one_euro")
        self.assertEqual(cfg.buffer_delay_ms, 0.0)
        self.assertEqual(cfg.pre_blink_discard_ms, 0.0)
        self.assertEqual(cfg.post_blink_hold_ms, 0.0)
        self.assertLessEqual(cfg.one_euro_min_cutoff, 0.30)
        self.assertGreaterEqual(cfg.drift_deadband_px, 20.0)

        stab = GazeStabilizer(2560, 1600, cfg)
        s0 = stab.update(400.0, 400.0, 1.0, 0.0, False)
        self.assertEqual((s0.gaze_x, s0.gaze_y), (400.0, 400.0))
        # Large saccade immediately advances toward target without artificial delay buffer
        s1 = stab.update(1800.0, 1000.0, 1.0, 0.033, False)
        self.assertGreater(s1.gaze_x, 1200.0)
        self.assertGreater(s1.gaze_y, 700.0)

    def test_drift_sensitivity_suppresses_slow_ocular_wander(self) -> None:
        stab = GazeStabilizer(2560, 1600, StabilizerConfig())
        t = 0.0
        stab.update(1000.0, 600.0, 1.0, t, False)
        outs = []
        for i in range(1, 30):  # ~1s of slow +/-22 px drift wander around (1000, 600)
            t += 0.033
            rx = 1000.0 + 22.0 * math.sin(i * 0.25)
            ry = 600.0 + 18.0 * math.cos(i * 0.20)
            s = stab.update(rx, ry, 1.0, t, False)
            outs.append((s.gaze_x, s.gaze_y))
        max_dev = max(math.hypot(x - 1000.0, y - 600.0) for x, y in outs)
        self.assertLess(max_dev, 2.0)

    def test_main_screen_gaze_overlay_lifecycle(self) -> None:
        import time as _t
        ov = ScreenGazeOverlay(enabled=True)
        ov.start()
        try:
            self.assertTrue(ov.active)
            ov.update(640, 360, visible=True, spot_locked=False, hold_remaining_sec=0.0, paused=False)
            _t.sleep(0.03)
            ov.update(700, 420, visible=True, spot_locked=True, hold_remaining_sec=2.5, paused=False)
            _t.sleep(0.03)
            ov.update(0, 0, visible=False)
            _t.sleep(0.02)
        finally:
            ov.stop()
        self.assertFalse(ov.active)


if __name__ == "__main__":
    unittest.main()
