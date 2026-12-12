"""Unit tests for Section 4 hand normalization and Section 5 8-command gesture vocabulary."""

from __future__ import annotations

import math
import unittest

import numpy as np

from core.types import GestureID, GestureState
from gestures.gesture_worker import GestureClassifier, GestureThresholds, correct_handedness
from gestures.normalizer import (
    INDEX_DIP,
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_DIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_DIP,
    PINKY_MCP,
    PINKY_PIP,
    PINKY_TIP,
    RING_DIP,
    RING_MCP,
    RING_PIP,
    RING_TIP,
    THUMB_CMC,
    THUMB_IP,
    THUMB_MCP,
    THUMB_TIP,
    WRIST,
    HandNormalizer,
)


def make_open_hand(cx: float = 0.5, cy: float = 0.65, scale: float = 0.16, roll_rad: float = 0.0) -> list[tuple[float, float, float]]:
    pts = [(0.0, 0.0, 0.0) for _ in range(21)]
    pts[WRIST] = (0.0, 0.0, 0.0)
    pts[THUMB_CMC] = (-0.35 * scale, -0.25 * scale, 0.0)
    pts[THUMB_MCP] = (-0.60 * scale, -0.55 * scale, 0.0)
    pts[THUMB_IP] = (-0.82 * scale, -0.82 * scale, 0.0)
    pts[THUMB_TIP] = (-1.00 * scale, -1.05 * scale, 0.0)

    pts[INDEX_MCP] = (-0.34 * scale, -0.95 * scale, 0.0)
    pts[INDEX_PIP] = (-0.36 * scale, -1.42 * scale, 0.0)
    pts[INDEX_DIP] = (-0.38 * scale, -1.75 * scale, 0.0)
    pts[INDEX_TIP] = (-0.40 * scale, -2.02 * scale, 0.0)

    pts[MIDDLE_MCP] = (0.0, -1.00 * scale, 0.0)
    pts[MIDDLE_PIP] = (0.0, -1.52 * scale, 0.0)
    pts[MIDDLE_DIP] = (0.0, -1.88 * scale, 0.0)
    pts[MIDDLE_TIP] = (0.0, -2.18 * scale, 0.0)

    pts[RING_MCP] = (0.30 * scale, -0.95 * scale, 0.0)
    pts[RING_PIP] = (0.32 * scale, -1.42 * scale, 0.0)
    pts[RING_DIP] = (0.34 * scale, -1.74 * scale, 0.0)
    pts[RING_TIP] = (0.36 * scale, -2.02 * scale, 0.0)

    pts[PINKY_MCP] = (0.58 * scale, -0.84 * scale, 0.0)
    pts[PINKY_PIP] = (0.64 * scale, -1.24 * scale, 0.0)
    pts[PINKY_DIP] = (0.68 * scale, -1.52 * scale, 0.0)
    pts[PINKY_TIP] = (0.72 * scale, -1.78 * scale, 0.0)

    c, s = math.cos(roll_rad), math.sin(roll_rad)
    out = []
    for x, y, z in pts:
        rx = x * c - y * s + cx
        ry = x * s + y * c + cy
        out.append((rx, ry, z))
    return out


def pinch_hand(pts: list[tuple[float, float, float]], tip_idx: int, ratio: float, scale: float) -> list[tuple[float, float, float]]:
    out = list(pts)
    ax, ay, az = out[THUMB_IP]
    tx, ty = ax + 0.1 * scale, ay - 0.1 * scale
    out[THUMB_TIP] = (tx, ty, az)
    out[tip_idx] = (tx + ratio * scale, ty, az)
    return out


def two_finger_pose(cx: float = 0.5, cy: float = 0.70, scale: float = 0.16) -> list[tuple[float, float, float]]:
    pts = make_open_hand(cx=cx, cy=cy, scale=scale)
    pts[RING_PIP] = (cx + 0.30 * scale, cy - 1.05 * scale, 0.0)
    pts[RING_DIP] = (cx + 0.28 * scale, cy - 0.90 * scale, 0.0)
    pts[RING_TIP] = (cx + 0.25 * scale, cy - 0.72 * scale, 0.0)
    pts[PINKY_PIP] = (cx + 0.55 * scale, cy - 0.95 * scale, 0.0)
    pts[PINKY_DIP] = (cx + 0.52 * scale, cy - 0.80 * scale, 0.0)
    pts[PINKY_TIP] = (cx + 0.48 * scale, cy - 0.65 * scale, 0.0)
    return pts


def fist_pose(cx: float = 0.5, cy: float = 0.65, scale: float = 0.16) -> list[tuple[float, float, float]]:
    pts = make_open_hand(cx=cx, cy=cy, scale=scale)
    for mcp, pip, dip, tip in [
        (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
        (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
        (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
        (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
    ]:
        mx, my, _ = pts[mcp]
        pts[pip] = (mx, my - 0.10 * scale, 0.0)
        pts[dip] = (mx, my + 0.25 * scale, 0.0)
        pts[tip] = (mx, my + 0.45 * scale, 0.0)
    return pts


class NormalizerAndGestureTests(unittest.TestCase):
    def test_normalization_invariance_and_buffer(self) -> None:
        norm = HandNormalizer(buffer_size=20)
        h_small = norm.normalize(make_open_hand(0.3, 0.4, scale=0.09), "Right", 0.95, 0.0)
        norm.clear_hand("Right")
        h_big = norm.normalize(make_open_hand(0.7, 0.8, scale=0.25), "Right", 0.95, 0.0)

        self.assertTrue(np.allclose(h_small.landmarks_norm[WRIST], [0.0, 0.0, 0.0]))
        self.assertAlmostEqual(float(np.linalg.norm(h_small.landmarks_norm[MIDDLE_MCP])), 1.0, places=4)
        self.assertAlmostEqual(h_small.pinch_distances["index"], h_big.pinch_distances["index"], places=4)
        self.assertAlmostEqual(h_small.curl_ratios["index"], h_big.curl_ratios["index"], places=4)
        self.assertEqual(correct_handedness("Left", True), "Right")

        # Fill N=20 trajectory buffer
        for i in range(25):
            norm.normalize(make_open_hand(0.5 + i * 0.005, 0.6, scale=0.15, roll_rad=i * 0.05), "Left", 0.9, i * 0.033)
        self.assertEqual(len(norm.get_history("Left")), 20)

        # 3D depth separation prevents false 2D overlap pinch
        norm.clear_hand("Right")
        overlap_2d = make_open_hand(0.5, 0.6, scale=0.16)
        tx, ty, _ = overlap_2d[THUMB_TIP]
        overlap_2d[INDEX_TIP] = (tx, ty, 0.14)  # same 2D xy, separated in z
        h_z = norm.normalize(overlap_2d, "Right", 0.95, 0.0)
        self.assertGreater(h_z.pinch_distances["index"], 0.75)

    def test_g01_palm_hold_and_g08_fist_hold(self) -> None:
        clf = GestureClassifier()
        t = 0.0
        palm_triggers = 0
        for _ in range(20):  # 0.66 s >= 0.5 s
            t += 0.033
            ev = clf.process_raw_hands([("Right", 0.95, make_open_hand())], t)
            if ev.name == GestureID.PALM_HOLD and ev.state == GestureState.TRIGGER:
                palm_triggers += 1
        self.assertEqual(palm_triggers, 1)

        fist_triggers = 0
        for _ in range(20):
            t += 0.033
            ev = clf.process_raw_hands([("Right", 0.95, fist_pose())], t)
            if ev.name == GestureID.FIST_HOLD and ev.state == GestureState.TRIGGER:
                fist_triggers += 1
        self.assertEqual(fist_triggers, 1)

        # Moving closed wrist while still holding fist emits ACTIVE deltas, then RELEASE on open
        ev_move = clf.process_raw_hands([("Right", 0.95, fist_pose(cx=0.54, cy=0.62))], t + 0.033)
        self.assertEqual(ev_move.name, GestureID.FIST_HOLD)
        self.assertEqual(ev_move.state, GestureState.ACTIVE)
        self.assertGreater(ev_move.delta_xy[0], 0.0)
        self.assertLess(ev_move.delta_xy[1], 0.0)

        ev_rel = clf.process_raw_hands([("Right", 0.95, make_open_hand(cx=0.54, cy=0.62))], t + 0.066)
        self.assertEqual(ev_rel.name, GestureID.FIST_HOLD)
        self.assertEqual(ev_rel.state, GestureState.RELEASE)

    def test_g02_index_tap_and_g04_middle_tap(self) -> None:
        clf = GestureClassifier()
        scale = 0.16
        open_h = make_open_hand(scale=scale)
        p_idx = pinch_hand(open_h, INDEX_TIP, 0.18, scale)

        ev1 = clf.process_raw_hands([("Right", 0.95, p_idx)], 0.10)
        self.assertEqual(ev1.name, GestureID.INDEX_PINCH_TAP)
        self.assertEqual(ev1.state, GestureState.ONSET)

        ev2 = clf.process_raw_hands([("Right", 0.95, open_h)], 0.25)  # 150 ms < 350 ms
        self.assertEqual(ev2.name, GestureID.INDEX_PINCH_TAP)
        self.assertEqual(ev2.state, GestureState.TRIGGER)

        p_mid = pinch_hand(open_h, MIDDLE_TIP, 0.18, scale)
        ev3 = clf.process_raw_hands([("Right", 0.95, p_mid)], 0.50)
        self.assertEqual(ev3.name, GestureID.MIDDLE_PINCH_TAP)
        self.assertEqual(ev3.state, GestureState.ONSET)

        ev4 = clf.process_raw_hands([("Right", 0.95, open_h)], 0.70)  # 200 ms < 400 ms
        self.assertEqual(ev4.name, GestureID.MIDDLE_PINCH_TAP)
        self.assertEqual(ev4.state, GestureState.TRIGGER)

    def test_g03_drag_and_g07_wrist_roll(self) -> None:
        clf = GestureClassifier()
        scale = 0.16
        t = 0.0
        events = []
        for i in range(18):  # ~0.58s with translation
            t += 0.033
            h = pinch_hand(make_open_hand(cx=0.4 + i * 0.01, cy=0.6, scale=scale), INDEX_TIP, 0.18, scale)
            events.append(clf.process_raw_hands([("Right", 0.95, h)], t))
        events.append(clf.process_raw_hands([("Right", 0.95, make_open_hand(cx=0.58, cy=0.6, scale=scale))], t + 0.033))
        self.assertTrue(any(e.name == GestureID.INDEX_PINCH_DRAG and e.state == GestureState.ACTIVE for e in events))
        self.assertEqual(events[-1].name, GestureID.INDEX_PINCH_DRAG)
        self.assertEqual(events[-1].state, GestureState.RELEASE)

        # G07 PINCH_WRIST_ROLL: stationary wrist, rotating roll angle
        clf.reset()
        t = 1.0
        roll_evs = []
        for i in range(18):
            t += 0.033
            h = pinch_hand(make_open_hand(cx=0.5, cy=0.6, scale=scale, roll_rad=i * 0.06), INDEX_TIP, 0.18, scale)
            roll_evs.append(clf.process_raw_hands([("Right", 0.95, h)], t))
        roll_evs.append(clf.process_raw_hands([("Right", 0.95, make_open_hand(cx=0.5, cy=0.6, scale=scale))], t + 0.033))
        self.assertTrue(any(e.name == GestureID.PINCH_WRIST_ROLL and e.state == GestureState.ACTIVE for e in roll_evs))
        self.assertEqual(roll_evs[-1].name, GestureID.PINCH_WRIST_ROLL)
        self.assertEqual(roll_evs[-1].state, GestureState.RELEASE)

    def test_g05_two_finger_swipe_and_g06_two_hand_spread(self) -> None:
        clf = GestureClassifier()
        scale = 0.16
        t = 0.0
        swipes = []
        for i in range(7):
            t += 0.033
            swipes.append(clf.process_raw_hands([("Right", 0.95, two_finger_pose(cx=0.5, cy=0.70 - i * 0.025, scale=scale))], t))
        self.assertTrue(any(e.name == GestureID.TWO_FINGER_SWIPE and e.direction == "UP" for e in swipes))

        # G06 Bimanual spread
        clf.reset()
        t = 2.0
        l_h = pinch_hand(make_open_hand(cx=0.35, cy=0.6, scale=scale), INDEX_TIP, 0.18, scale)
        r_h = pinch_hand(make_open_hand(cx=0.65, cy=0.6, scale=scale), INDEX_TIP, 0.18, scale)
        ev_on = clf.process_raw_hands([("Left", 0.95, l_h), ("Right", 0.95, r_h)], t)
        self.assertEqual(ev_on.name, GestureID.TWO_HAND_SPREAD)
        self.assertEqual(ev_on.state, GestureState.ONSET)

        l_wide = pinch_hand(make_open_hand(cx=0.25, cy=0.6, scale=scale), INDEX_TIP, 0.18, scale)
        r_wide = pinch_hand(make_open_hand(cx=0.75, cy=0.6, scale=scale), INDEX_TIP, 0.18, scale)
        ev_act = clf.process_raw_hands([("Left", 0.95, l_wide), ("Right", 0.95, r_wide)], t + 0.05)
        self.assertEqual(ev_act.name, GestureID.TWO_HAND_SPREAD)
        self.assertEqual(ev_act.state, GestureState.ACTIVE)
        self.assertGreater(ev_act.analog_value, 0.0)
        self.assertEqual(ev_act.direction, "OUT")

        # Dropout mid-spread triggers CANCEL
        ev_drop = clf.process_raw_hands([], t + 0.10)
        self.assertEqual(ev_drop.state, GestureState.CANCEL)


if __name__ == "__main__":
    unittest.main()
