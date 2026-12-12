"""Debug HUD overlay (Milestone 5): gaze reticle, locked target, hand skeleton, FSM state & latency."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from core.types import FSMState, FramePacket, FusionSnapshot, GestureEvent

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)

FSM_COLORS = {
    FSMState.PAUSED: (50, 75, 200),
    FSMState.IDLE_ARMED: (45, 155, 60),
    FSMState.TARGET_LOCKED: (0, 180, 240),
    FSMState.ACTIVE_CONTINUOUS: (210, 130, 30),
    FSMState.COOLDOWN: (130, 100, 170),
}


def draw_normalized_hands(canvas: np.ndarray, gesture: GestureEvent | None) -> None:
    if gesture is None or not gesture.hands:
        return
    h, w = canvas.shape[:2]
    for hand in gesture.hands:
        # Reconstruct image coordinates from wrist_xy + palm_scale * landmarks_norm
        pts = []
        wx, wy = hand.wrist_xy
        s = hand.palm_scale
        for lx, ly, _ in hand.landmarks_norm:
            px = int((wx + lx * s) * w)
            py = int((wy + ly * s) * h)
            pts.append((px, py))

        for a, b in HAND_CONNECTIONS:
            cv2.line(canvas, pts[a], pts[b], (80, 230, 130), 2, cv2.LINE_AA)
        for idx, (px, py) in enumerate(pts):
            col = (0, 165, 255) if idx in (4, 8, 12) else (240, 240, 240)
            cv2.circle(canvas, (px, py), 5 if idx in (4, 8, 12) else 3, col, -1)

        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        txt = f"{hand.handedness} roll={hand.roll_deg:+.0f}d pIdx={hand.pinch_distances['index']:.2f}"
        cv2.putText(
            canvas,
            txt,
            (max(8, min(xs)), max(68, min(ys) - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (95, 235, 135),
            2,
            cv2.LINE_AA,
        )


def render_debug_hud(
    packet: FramePacket,
    snapshot: FusionSnapshot,
    screen_w: int,
    screen_h: int,
    cam_fps: float,
    gaze_ms: float,
    gesture_ms: float,
    dry_run: bool,
    recent_actions: Sequence[str] = (),
    stabilizer_info: str = "",
) -> np.ndarray:
    """Compose real-time HUD without saving any camera frames."""
    canvas = packet.frame_bgr.copy()
    h, w = canvas.shape[:2]

    # Top FSM + Mode + Latency Banner
    banner_col = FSM_COLORS.get(snapshot.fsm_state, (60, 60, 60))
    cv2.rectangle(canvas, (0, 0), (w, 46), banner_col, -1)
    run_mode = "DRY-RUN" if dry_run else "LIVE"
    total_ms = gaze_ms + gesture_ms
    header = (
        f"[{run_mode}] FSM: {snapshot.fsm_state.value}  |  "
        f"FPS: {cam_fps:4.1f}  |  Gaze: {gaze_ms:4.1f}ms  Gest: {gesture_ms:4.1f}ms  "
        f"Sync: {snapshot.sync_delta_ms:4.1f}ms  Total: {total_ms:4.1f}ms"
    )
    cv2.putText(canvas, header, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

    draw_normalized_hands(canvas, snapshot.gesture)

    # Telemetry box (left)
    g = snapshot.gaze
    ge = snapshot.gesture
    lines = [
        (
            f"Gaze: ({int(g.gaze_x)}, {int(g.gaze_y)}) [STATIONARY {snapshot.hold_remaining_sec:.1f}s @ {snapshot.locked_xy}]"
            if (g and snapshot.spot_locked and snapshot.hold_remaining_sec > 0.0)
            else (
                f"Gaze: ({int(g.gaze_x)}, {int(g.gaze_y)}) cal={g.calibrated} blink={g.is_blinking}"
                if g
                else "Gaze: waiting..."
            )
        ),
        f"Gesture: {ge.name.value} [{ge.state.value}] dir={ge.direction or '-'} val={ge.analog_value:+.2f}" if ge else "Gesture: waiting...",
        (
            f"Spot Lock: HOLD {snapshot.hold_remaining_sec:.1f}s @ {snapshot.locked_xy} (Gesture or Timer: Unlock)"
            if (snapshot.spot_locked and snapshot.hold_remaining_sec > 0.0)
            else (
                f"Spot Lock: PINNED @ {snapshot.locked_xy} (Wrist: Adjust | Fist/L: Unlock)"
                if snapshot.spot_locked
                else f"Locked Target: {snapshot.locked_xy if snapshot.locked_xy else 'None'} | Pointer: {snapshot.pointer_xy}"
            )
        ),
        f"Stabilizer: {stabilizer_info}" if stabilizer_info else "Stabilizer: n/a",
        "Hotkeys: [C] Calibrate  [L] Lock/Unlock Spot  [P] Pause/Arm  [ESC/Q] Quit",
    ]
    y = 74
    for line in lines:
        cv2.rectangle(canvas, (10, y - 19), (min(w - 10, 22 + len(line) * 9), y + 7), (16, 20, 30), -1)
        cv2.putText(canvas, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 242, 250), 1, cv2.LINE_AA)
        y += 27

    # Recent Dispatched Commands (bottom-left)
    if recent_actions:
        ry = h - 18
        for item in reversed(list(recent_actions)[-4:]):
            cv2.rectangle(canvas, (10, ry - 18), (min(w - 280, 22 + len(item) * 9), ry + 6), (16, 20, 30), -1)
            cv2.putText(canvas, f"CMD: {item}", (16, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (125, 225, 250), 1, cv2.LINE_AA)
            ry -= 24

    # Mini Screen Map (bottom-right) showing Gaze Reticle + Locked Target Marker
    map_w = 270
    map_h = max(120, int(map_w * screen_h / max(1, screen_w)))
    x0 = w - map_w - 16
    y0 = h - map_h - 16
    cv2.rectangle(canvas, (x0, y0), (x0 + map_w, y0 + map_h), (18, 24, 38), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + map_w, y0 + map_h), (90, 120, 160), 1)
    cv2.putText(canvas, "Screen Gaze & Lock", (x0 + 8, y0 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 200, 220), 1)

    if g is not None:
        gx_m = x0 + int((g.gaze_x / max(1, screen_w)) * map_w)
        gy_m = y0 + int((g.gaze_y / max(1, screen_h)) * map_h)
        cv2.circle(canvas, (gx_m, gy_m), 7, (70, 235, 255), 1, cv2.LINE_AA)
        cv2.drawMarker(canvas, (gx_m, gy_m), (70, 235, 255), cv2.MARKER_CROSS, 12, 1)

    if snapshot.locked_xy is not None:
        lx_m = x0 + int((snapshot.locked_xy[0] / max(1, screen_w)) * map_w)
        ly_m = y0 + int((snapshot.locked_xy[1] / max(1, screen_h)) * map_h)
        cv2.circle(canvas, (lx_m, ly_m), 9, (0, 255, 140), 2, cv2.LINE_AA)
        if snapshot.spot_locked:
            cv2.drawMarker(canvas, (lx_m, ly_m), (0, 255, 140), cv2.MARKER_TILTED_CROSS, 12, 2)
            tag = f"HOLD {snapshot.hold_remaining_sec:.1f}s" if snapshot.hold_remaining_sec > 0.0 else "PINNED"
            cv2.putText(canvas, tag, (x0 + map_w - 78, y0 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 140), 1)

    px_m = x0 + int((snapshot.pointer_xy[0] / max(1, screen_w)) * map_w)
    py_m = y0 + int((snapshot.pointer_xy[1] / max(1, screen_h)) * map_h)
    cv2.circle(canvas, (px_m, py_m), 4, (0, 120, 255), -1)
    return canvas
