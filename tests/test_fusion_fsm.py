"""Unit tests for Section 6 Multimodal Fusion FSM rules."""

from __future__ import annotations

import unittest

from core.types import FSMState, GazeSample, GestureEvent, GestureID, GestureState, NormalizedHand
from fusion.fusion_engine import FusionConfig, FusionEngine
import numpy as np


def dummy_hand() -> NormalizedHand:
    return NormalizedHand(
        handedness="Right",
        confidence=0.95,
        palm_scale=0.15,
        wrist_xy=(0.5, 0.6),
        landmarks_norm=np.zeros((21, 3)),
        pinch_distances={"index": 0.2, "middle": 0.8, "ring": 0.9, "pinky": 1.0},
        curl_ratios={"index": 1.5, "middle": 1.5, "ring": 1.5, "pinky": 1.5},
        extended={"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True},
        curled={"index": False, "middle": False, "ring": False, "pinky": False},
        roll_deg=0.0,
        wrist_velocity=(0.0, 0.0),
        roll_delta_deg=0.0,
    )


class FusionFSMTests(unittest.TestCase):
    def test_zero_gaze_only_triggers(self) -> None:
        fsm = FusionEngine(2560, 1600)
        for i in range(200):
            t = i * 0.03
            snap = fsm.step(GazeSample(100 + i * 5, 400, 100, 400, 1.0, t), None, t)
            self.assertIsNone(snap.command)
            self.assertEqual(snap.fsm_state, FSMState.IDLE_ARMED)

    def test_target_lock_freezes_gaze_and_enforces_cooldown(self) -> None:
        fsm = FusionEngine(2560, 1600, FusionConfig(sync_window_ms=200, cooldown_ms=300))
        h = (dummy_hand(),)

        # Gesture ONSET at gaze (800, 500) -> locks target
        ev_on = GestureEvent(GestureID.INDEX_PINCH_TAP, "Right", GestureState.ONSET, 0.2, "", (0.0, 0.0), 0.95, 1.0, h)
        s1 = fsm.step(GazeSample(800, 500, 800, 500, 1.0, 1.0), ev_on, 1.0)
        self.assertEqual(s1.fsm_state, FSMState.TARGET_LOCKED)
        self.assertEqual(s1.locked_xy, (800, 500))

        # User's eye saccades to (1900, 1200) before pinch release; click MUST land at frozen (800, 500)
        ev_trig = GestureEvent(GestureID.INDEX_PINCH_TAP, "Right", GestureState.TRIGGER, 0.15, "", (0.0, 0.0), 0.95, 1.15, h)
        s2 = fsm.step(GazeSample(1900, 1200, 1900, 1200, 1.0, 1.15), ev_trig, 1.15)
        self.assertEqual(s2.fsm_state, FSMState.COOLDOWN)
        assert s2.command is not None
        self.assertEqual(s2.command.action_name, "left_click")
        self.assertEqual((s2.command.x_px, s2.command.y_px), (800, 500))

        # Trigger during cooldown (< 300ms) is ignored
        ev_early = GestureEvent(GestureID.INDEX_PINCH_TAP, "Right", GestureState.ONSET, 0.2, "", (0.0, 0.0), 0.95, 1.25, h)
        s3 = fsm.step(GazeSample(1900, 1200, 1900, 1200, 1.0, 1.25), ev_early, 1.25)
        self.assertEqual(s3.fsm_state, FSMState.COOLDOWN)
        self.assertIsNone(s3.command)

        # After cooldown expires (>= 1.45s), returns to IDLE_ARMED
        s4 = fsm.step(GazeSample(1900, 1200, 1900, 1200, 1.0, 1.50), None, 1.50)
        self.assertEqual(s4.fsm_state, FSMState.IDLE_ARMED)

    def test_dropout_safety_cancels_active_drag(self) -> None:
        fsm = FusionEngine(2560, 1600, FusionConfig(dropout_grace_ms=100))
        h = (dummy_hand(),)
        fsm.step(GazeSample(600, 600, 600, 600, 1.0, 1.0), GestureEvent(GestureID.INDEX_PINCH_TAP, "Right", GestureState.ONSET, 0.2, "", (0.0, 0.0), 0.95, 1.0, h), 1.0)
        s_act = fsm.step(GazeSample(600, 600, 600, 600, 1.0, 1.4), GestureEvent(GestureID.INDEX_PINCH_DRAG, "Right", GestureState.ACTIVE, 0.1, "", (0.05, 0.0), 0.95, 1.4, h), 1.4)
        self.assertEqual(s_act.fsm_state, FSMState.ACTIVE_CONTINUOUS)

        # Hand disappears (CANCEL or empty hands past grace window)
        s_drop = fsm.step(GazeSample(600, 600, 600, 600, 1.0, 1.6), GestureEvent(GestureID.INDEX_PINCH_DRAG, "Right", GestureState.CANCEL, 0.0, "", (0.0, 0.0), 0.0, 1.6, ()), 1.6)
        self.assertEqual(s_drop.fsm_state, FSMState.IDLE_ARMED)
        assert s_drop.command is not None
        self.assertTrue(s_drop.command.is_cancel)

    def test_temporal_sync_window_and_palm_clutch(self) -> None:
        fsm = FusionEngine(2560, 1600, FusionConfig(sync_window_ms=200))
        h = (dummy_hand(),)

        # Desynced > 200 ms is dropped
        s_desync = fsm.step(GazeSample(500, 500, 500, 500, 1.0, 1.0), GestureEvent(GestureID.INDEX_PINCH_TAP, "Right", GestureState.ONSET, 0.2, "", (0.0, 0.0), 0.95, 1.35, h), 1.35)
        self.assertEqual(s_desync.reason, "desync_drop")
        self.assertEqual(s_desync.fsm_state, FSMState.IDLE_ARMED)

        # G01 PALM_HOLD toggles PAUSED <-> IDLE_ARMED
        s_p = fsm.step(GazeSample(500, 500, 500, 500, 1.0, 2.0), GestureEvent(GestureID.PALM_HOLD, "Right", GestureState.TRIGGER, 0.55, "", (0.0, 0.0), 0.95, 2.0, h), 2.0)
        self.assertEqual(s_p.fsm_state, FSMState.PAUSED)
        s_r = fsm.step(GazeSample(500, 500, 500, 500, 1.0, 3.0), GestureEvent(GestureID.PALM_HOLD, "Right", GestureState.TRIGGER, 0.55, "", (0.0, 0.0), 0.95, 3.0, h), 3.0)
        self.assertEqual(s_r.fsm_state, FSMState.IDLE_ARMED)

    def test_fist_locks_last_gaze_wrist_adjusts_and_unlocks(self) -> None:
        fsm = FusionEngine(
            2560,
            1600,
            FusionConfig(cooldown_ms=300, wrist_adjust_gain_px=900.0, post_adjust_hold_sec=3.0),
        )
        h = (dummy_hand(),)

        # 1) Lock WITHOUT wrist move -> manual toggle until second G08
        s_pin = fsm.step(
            GazeSample(900, 400, 900, 400, 1.0, 0.2),
            GestureEvent(GestureID.FIST_HOLD, "Right", GestureState.TRIGGER, 0.52, "", (0.0, 0.0), 0.95, 0.2, h),
            0.2,
        )
        self.assertTrue(s_pin.spot_locked)
        self.assertEqual(s_pin.hold_remaining_sec, 0.0)
        s_unpin = fsm.step(
            GazeSample(900, 400, 900, 400, 1.0, 0.5),
            GestureEvent(GestureID.FIST_HOLD, "Right", GestureState.TRIGGER, 0.52, "", (0.0, 0.0), 0.95, 0.5, h),
            0.5,
        )
        self.assertFalse(s_unpin.spot_locked)

        # 2) Lock -> Closed-wrist readjust -> Open fist => stays stationary for 3s then auto-unlocks
        s_lock = fsm.step(
            GazeSample(1100, 620, 1100, 620, 1.0, 1.0),
            GestureEvent(GestureID.FIST_HOLD, "Right", GestureState.TRIGGER, 0.52, "", (0.0, 0.0), 0.95, 1.0, h),
            1.0,
        )
        self.assertTrue(s_lock.spot_locked)
        self.assertEqual(s_lock.locked_xy, (1100, 620))
        assert s_lock.command is not None
        self.assertEqual(s_lock.command.action_name, "lock_gaze_spot")
        self.assertFalse(s_lock.command.is_cancel)

        s_adj = fsm.step(
            GazeSample(2200, 200, 2200, 200, 1.0, 1.05),
            GestureEvent(GestureID.FIST_HOLD, "Right", GestureState.ACTIVE, 0.57, "", (0.05, -0.04), 0.95, 1.05, h),
            1.05,
        )
        self.assertTrue(s_adj.spot_locked)
        self.assertEqual(s_adj.locked_xy, (1145, 584))
        assert s_adj.command is not None
        self.assertEqual(s_adj.command.action_name, "wrist_adjust_cursor")

        # Opening fist starts 3.0s stationary hold
        s_rel = fsm.step(
            GazeSample(2200, 200, 2200, 200, 1.0, 1.10),
            GestureEvent(GestureID.FIST_HOLD, "Right", GestureState.RELEASE, 0.0, "", (0.0, 0.0), 0.95, 1.10, h),
            1.10,
        )
        self.assertTrue(s_rel.spot_locked)
        self.assertAlmostEqual(s_rel.hold_remaining_sec, 3.0, delta=0.05)

        # At t=3.50 (2.4s elapsed < 3.0s), stays stationary at (1145, 584) even as eyes wander
        s_mid = fsm.step(GazeSample(2400, 100, 2400, 100, 1.0, 3.50), None, 3.50)
        self.assertTrue(s_mid.spot_locked)
        self.assertEqual(s_mid.pointer_xy, (1145, 584))
        self.assertAlmostEqual(s_mid.hold_remaining_sec, 0.60, delta=0.05)

        # At t=4.15 (>= 4.10s), stationary hold expires automatically & follows live gaze
        s_exp = fsm.step(GazeSample(2400, 100, 2400, 100, 1.0, 4.15), None, 4.15)
        self.assertFalse(s_exp.spot_locked)
        self.assertEqual(s_exp.hold_remaining_sec, 0.0)
        self.assertEqual(s_exp.pointer_xy, (2400, 100))

        # 3) Lock -> Closed-wrist readjust -> Open fist -> New gesture command (G02) clicks & unlocks immediately
        fsm.step(GazeSample(1100, 620, 1100, 620, 1.0, 5.0), GestureEvent(GestureID.FIST_HOLD, "Right", GestureState.TRIGGER, 0.52, "", (0.0, 0.0), 0.95, 5.0, h), 5.0)
        fsm.step(GazeSample(2200, 200, 2200, 200, 1.0, 5.05), GestureEvent(GestureID.FIST_HOLD, "Right", GestureState.ACTIVE, 0.57, "", (0.05, -0.04), 0.95, 5.05, h), 5.05)
        fsm.step(GazeSample(2200, 200, 2200, 200, 1.0, 5.10), GestureEvent(GestureID.FIST_HOLD, "Right", GestureState.RELEASE, 0.0, "", (0.0, 0.0), 0.95, 5.10, h), 5.10)

        fsm.step(GazeSample(2200, 200, 2200, 200, 1.0, 5.40), GestureEvent(GestureID.INDEX_PINCH_TAP, "Right", GestureState.ONSET, 0.2, "", (0.0, 0.0), 0.95, 5.40, h), 5.40)
        s_click = fsm.step(GazeSample(2200, 200, 2200, 200, 1.0, 5.50), GestureEvent(GestureID.INDEX_PINCH_TAP, "Right", GestureState.TRIGGER, 0.15, "", (0.0, 0.0), 0.95, 5.50, h), 5.50)
        assert s_click.command is not None
        self.assertEqual(s_click.command.action_name, "left_click")
        self.assertEqual((s_click.command.x_px, s_click.command.y_px), (1145, 584))
        # New gesture completed -> stationary lock releases right away!
        self.assertFalse(s_click.spot_locked)
        s_after = fsm.step(GazeSample(2200, 200, 2200, 200, 1.0, 5.55), None, 5.55)
        self.assertEqual(s_after.pointer_xy, (2200, 200))

    def test_mixed_mouse_input_and_realtime_cooldown(self) -> None:
        fsm = FusionEngine(2560, 1600, FusionConfig(cooldown_ms=300))
        h = (dummy_hand(),)

        # During COOLDOWN (not paused), real-time pointer_xy follows fresh gaze instead of freezing
        fsm.step(GazeSample(500, 500, 500, 500, 1.0, 1.0), GestureEvent(GestureID.INDEX_PINCH_TAP, "Right", GestureState.ONSET, 0.2, "", (0.0, 0.0), 0.95, 1.0, h), 1.0)
        s_click = fsm.step(GazeSample(500, 500, 500, 500, 1.0, 1.1), GestureEvent(GestureID.INDEX_PINCH_TAP, "Right", GestureState.TRIGGER, 0.15, "", (0.0, 0.0), 0.95, 1.1, h), 1.1)
        self.assertEqual(s_click.fsm_state, FSMState.COOLDOWN)
        s_cd_move = fsm.step(GazeSample(1600, 900, 1600, 900, 1.0, 1.2), None, 1.2)
        self.assertEqual(s_cd_move.fsm_state, FSMState.COOLDOWN)
        self.assertEqual(s_cd_move.pointer_xy, (1600, 900))

        # After cooldown, hardware mouse coordinates coexist cleanly with gesture triggers without external_pause
        fsm.step(GazeSample(1600, 900, 1600, 900, 1.0, 1.5), None, 1.5)
        s_on = fsm.step(
            GazeSample(1600, 900, 1600, 900, 1.0, 1.6),
            GestureEvent(GestureID.INDEX_PINCH_TAP, "Right", GestureState.ONSET, 0.2, "", (0.0, 0.0), 0.95, 1.6, h),
            1.6,
            external_pause=False,
            physical_cursor_xy=(340, 260),
        )
        self.assertEqual(s_on.fsm_state, FSMState.TARGET_LOCKED)
        self.assertEqual(s_on.locked_xy, (340, 260))


if __name__ == "__main__":
    unittest.main()
