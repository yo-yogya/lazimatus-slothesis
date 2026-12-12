"""Concurrent multimodal pipeline orchestrator & CLI entrypoint."""

from __future__ import annotations

import argparse
import io
import logging
import math
from pathlib import Path
import sys
import threading
import time

import cv2

from actions.dispatcher import CommandDispatcher, PhysicalMouseGuard, enable_dpi_awareness, get_cursor_pos
from core.camera_worker import CameraWorker
from core.config_loader import AppConfig, load_config, resolve_writable_path
from core.types import FSMState, FusionSnapshot, GazeSample, GestureEvent, GestureID, GestureState
from fusion.fusion_engine import FusionConfig, FusionEngine
from gaze.gaze_worker import GazeWorker, run_eyetrax_calibration
from gestures.gesture_worker import GestureWorker
from ui.debug_hud import render_debug_hud
from ui.screen_overlay import ScreenGazeOverlay

logger = logging.getLogger(__name__)


def _ensure_stdio() -> None:
    if sys.stdout is None:
        sys.stdout = io.StringIO()
    if sys.stderr is None:
        sys.stderr = io.StringIO()


def run_calibration_mode(
    cfg: AppConfig,
    method: str | None = None,
    stop_event: threading.Event | None = None,
) -> bool:
    """Run EyeTrax calibration (9p | 5p | lissajous) and persist model."""
    enable_dpi_awareness()
    cam_cfg = cfg.camera
    gaze_cfg = cfg.gaze

    cam = CameraWorker(
        device_id=int(cam_cfg.get("device_id", 0)),
        width=int(cam_cfg.get("width", 1280)),
        height=int(cam_cfg.get("height", 720)),
        target_fps=int(cam_cfg.get("target_fps", 30)),
        mirror=bool(cam_cfg.get("mirror", True)),
        low_light_fps_boost=bool(cam_cfg.get("low_light_fps_boost", True)),
    )
    cam.start()
    gaze_worker = GazeWorker(cam.gaze_queue, gaze_cfg)
    try:
        m = method or str(gaze_cfg.get("calibration_method", "9p"))
        if stop_event is not None and stop_event.is_set():
            return False
        ok = gaze_worker.calibrate_blocking(method=m)
        logger.info("Calibration (%s) finished: success=%s", m, ok)
        return ok
    finally:
        gaze_worker.estimator.close()
        cam.stop()


def run_multimodal_pipeline(
    cfg: AppConfig,
    dry_run: bool | None = None,
    show_hud: bool | None = None,
    show_screen_overlay: bool | None = None,
    hand_only: bool = False,
    duration_sec: float | None = None,
    stop_event: threading.Event | None = None,
) -> dict[str, float]:
    """Run camera_worker + gaze_worker + gesture_worker + fusion_engine."""
    enable_dpi_awareness()
    cam_cfg = cfg.camera
    gaze_cfg = cfg.gaze
    gest_cfg = cfg.gestures
    fus_cfg = cfg.fusion
    act_cfg = cfg.actions
    ui_cfg = cfg.ui

    is_dry = bool(act_cfg.get("dry_run", True)) if dry_run is None else dry_run
    follow_cursor = bool(act_cfg.get("follow_gaze_cursor", True))
    hud_enabled = bool(ui_cfg.get("show_hud", True)) if show_hud is None else show_hud
    overlay_enabled = bool(ui_cfg.get("show_screen_overlay", True)) if show_screen_overlay is None else show_screen_overlay
    win_name = str(ui_cfg.get("hud_window_name", "Lazimatus Slothesis HUD"))

    cam = CameraWorker(
        device_id=int(cam_cfg.get("device_id", 0)),
        width=int(cam_cfg.get("width", 1280)),
        height=int(cam_cfg.get("height", 720)),
        target_fps=int(cam_cfg.get("target_fps", 30)),
        mirror=bool(cam_cfg.get("mirror", True)),
        low_light_fps_boost=bool(cam_cfg.get("low_light_fps_boost", True)),
    )
    cam.start()

    gaze_worker = None if hand_only else GazeWorker(cam.gaze_queue, gaze_cfg)
    gesture_worker = GestureWorker(cam.gesture_queue, gest_cfg)

    if gaze_worker is not None:
        screen_w, screen_h = gaze_worker.screen_w, gaze_worker.screen_h
        gaze_worker.start()
    else:
        from eyetrax.utils.screen import get_screen_size

        screen_w, screen_h = get_screen_size()
    gesture_worker.start()

    fusion = FusionEngine(screen_w, screen_h, FusionConfig.from_dict(fus_cfg, act_cfg))
    dispatcher = CommandDispatcher(
        dry_run=is_dry,
        backend=str(act_cfg.get("backend", "win32")),
        scroll_notches=int(act_cfg.get("scroll_notches", 3)),
        zoom_sensitivity=float(act_cfg.get("zoom_sensitivity", 12.0)),
        dial_mode=str(act_cfg.get("dial_mode", "volume")),
    )
    pause_on_mouse = bool(fus_cfg.get("pause_on_physical_mouse", False))
    mouse_yield_sec = max(0.0, float(fus_cfg.get("mouse_yield_ms", 1500.0)) / 1000.0)
    saccade_break_px = max(float(gaze_cfg.get("saccade_exit_px", 165.0)), 240.0)
    mouse_guard = PhysicalMouseGuard(pause_sec=max(0.2, mouse_yield_sec))
    mouse_guard.start()
    screen_overlay = ScreenGazeOverlay(enabled=overlay_enabled and not hand_only)
    screen_overlay.start()

    t0 = time.perf_counter()
    ticks = 0
    dispatched_count = 0
    cal_hotkey = str(gaze_cfg.get("calibration_hotkey", "c")).lower()
    prev_hw_moving = False
    gaze_at_hw_start: tuple[float, float] | None = None

    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            now = time.perf_counter()
            if duration_sec is not None and (now - t0) >= duration_sec:
                break

            pkt = cam.latest_frame()
            g_ev: GestureEvent | None = gesture_worker.latest_event()
            if gaze_worker is not None:
                live_gaze = gaze_worker.latest_sample()
                if g_ev is not None and g_ev.name != GestureID.NONE and g_ev.state in (GestureState.ONSET, GestureState.TRIGGER):
                    gaze_s: GazeSample | None = gaze_worker.nearest_sample(
                        g_ev.timestamp,
                        max_delta_sec=fusion.cfg.sync_window_ms / 1000.0,
                    ) or live_gaze
                else:
                    gaze_s = live_gaze
            else:
                live_gaze = GazeSample(screen_w * 0.5, screen_h * 0.5, screen_w * 0.5, screen_h * 0.5, 1.0, now)
                gaze_s = live_gaze

            hw_moving = mouse_guard.is_moving(now, mouse_yield_sec)
            if hw_moving and not prev_hw_moving:
                if live_gaze is not None and live_gaze.calibrated and live_gaze.confidence > 0.0 and not live_gaze.is_blinking:
                    gaze_at_hw_start = (live_gaze.gaze_x, live_gaze.gaze_y)
                else:
                    gaze_at_hw_start = None
            elif not hw_moving:
                gaze_at_hw_start = None

            ext_pause = hw_moving if pause_on_mouse else False
            cur_hw_xy = get_cursor_pos()
            if (
                hw_moving
                and not pause_on_mouse
                and not fusion.spot_locked
                and not mouse_guard.has_hw_button_held()
                and live_gaze is not None
                and live_gaze.calibrated
                and live_gaze.confidence > 0.0
                and not live_gaze.is_blinking
                and mouse_guard.elapsed_since_move(now) >= 0.45
                and math.hypot(live_gaze.gaze_x - cur_hw_xy[0], live_gaze.gaze_y - cur_hw_xy[1]) >= saccade_break_px
                and (gaze_at_hw_start is None or math.hypot(live_gaze.gaze_x - gaze_at_hw_start[0], live_gaze.gaze_y - gaze_at_hw_start[1]) >= 180.0)
            ):
                # User intentionally shifted eyes to a new region after pausing mouse -> resume real-time gaze cursor
                mouse_guard.clear_move()
                hw_moving = False
                gaze_at_hw_start = None
            prev_hw_moving = hw_moving

            physical_cursor_xy = cur_hw_xy if (hw_moving and not pause_on_mouse and not is_dry) else None
            snap: FusionSnapshot = fusion.step(
                gaze_s,
                g_ev,
                now,
                external_pause=ext_pause,
                physical_cursor_xy=physical_cursor_xy,
            )

            # Always point OS cursor at real-time gaze location (or pinned/wrist-adjusted spot) in live mode
            should_move_realtime = (
                follow_cursor
                and not is_dry
                and not hand_only
                and not ext_pause
                and physical_cursor_xy is None
                and (
                    snap.spot_locked
                    or (
                        snap.fsm_state in (FSMState.IDLE_ARMED, FSMState.COOLDOWN)
                        and live_gaze is not None
                        and live_gaze.calibrated
                        and live_gaze.confidence > 0.0
                        and not live_gaze.is_blinking
                    )
                )
            )
            if should_move_realtime:
                if dispatcher.move_cursor(snap.pointer_xy[0], snap.pointer_xy[1], min_delta_px=1):
                    mouse_guard.sync_cursor(snap.pointer_xy)

            # Always show main-screen gaze pointer (stationary at locked/adjusted spot for 3s, or live gaze)
            if snap.spot_locked:
                ox, oy = snap.locked_xy or snap.pointer_xy
                screen_overlay.update(
                    ox,
                    oy,
                    visible=True,
                    spot_locked=True,
                    hold_remaining_sec=snap.hold_remaining_sec,
                    paused=(snap.fsm_state == FSMState.PAUSED),
                )
            elif live_gaze is not None and live_gaze.calibrated and live_gaze.confidence > 0.0:
                screen_overlay.update(
                    int(round(live_gaze.gaze_x)),
                    int(round(live_gaze.gaze_y)),
                    visible=True,
                    spot_locked=False,
                    hold_remaining_sec=0.0,
                    paused=(snap.fsm_state == FSMState.PAUSED),
                )
            else:
                screen_overlay.update(0, 0, visible=False)

            if snap.command is not None:
                res = dispatcher.dispatch(snap.command)
                if res is not None:
                    dispatched_count += 1
                    if not is_dry and snap.command.action_name in (
                        "left_click",
                        "right_click",
                        "drag_move",
                        "lock_gaze_spot",
                        "wrist_adjust_cursor",
                    ):
                        mouse_guard.sync_cursor((snap.command.x_px, snap.command.y_px))

            ticks += 1
            if hud_enabled and pkt is not None:
                stab_info = ""
                if gaze_worker is not None:
                    st = gaze_worker.stabilizer
                    if st.cfg.mode.strip().lower() == "fixation_cluster":
                        lock_tag = "SHAKE-LOCKED" if st.is_shaking_locked else "MOVING"
                        stab_info = f"{st.cfg.mode} ({lock_tag}, rms={st.window_rms_px:.0f}px, delay={st.cfg.buffer_delay_ms:.0f}ms)"
                    else:
                        stab_info = f"{st.cfg.mode} (0ms delay)"
                canvas = render_debug_hud(
                    packet=pkt,
                    snapshot=snap,
                    screen_w=screen_w,
                    screen_h=screen_h,
                    cam_fps=cam.fps,
                    gaze_ms=gaze_worker.latency_ms if gaze_worker else 0.0,
                    gesture_ms=gesture_worker.latency_ms,
                    dry_run=is_dry,
                    recent_actions=dispatcher.history,
                    stabilizer_info=stab_info,
                )
                cv2.imshow(win_name, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                if key in (ord("p"), ord("P")):
                    fusion.toggle_pause()
                if key in (ord("l"), ord("L")):
                    locked_now, tgt = fusion.toggle_spot_lock()
                    if not is_dry and locked_now:
                        if dispatcher.move_cursor(tgt[0], tgt[1], min_delta_px=1):
                            mouse_guard.sync_cursor(tgt)
                if gaze_worker is not None and key in (ord(cal_hotkey), ord(cal_hotkey.upper())):
                    cv2.destroyWindow(win_name)
                    gaze_worker.calibrate_blocking()
            else:
                time.sleep(0.015)
    finally:
        dispatcher.release_all()
        screen_overlay.stop()
        mouse_guard.stop()
        gesture_worker.stop()
        if gaze_worker is not None:
            gaze_worker.stop()
        cam.stop()
        if hud_enabled:
            cv2.destroyAllWindows()

    dt = max(1e-3, time.perf_counter() - t0)
    return {
        "duration_s": dt,
        "cam_fps": cam.fps,
        "ticks": float(ticks),
        "dispatched": float(dispatched_count),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lazimatus-slothesis",
        description="Lazimatus Slothesis — Couch-Ready EyeTrax Gaze + MediaPipe 8-Gesture Controller",
    )
    p.add_argument(
        "mode",
        nargs="?",
        default="gui",
        choices=["gui", "run", "calibrate", "hand-preview"],
        help="Operating mode (default: gui Control Hub).",
    )
    p.add_argument("--config", type=Path, default=None, help="Path to config.yaml.")
    p.add_argument("--calib-method", choices=["9p", "5p", "lissajous"], default=None, help="Calibration routine.")
    p.add_argument("--live", action="store_true", help="Execute live OS actions (default is dry-run).")
    p.add_argument("--no-hud", action="store_true", help="Disable OpenCV Debug HUD.")
    p.add_argument("--no-screen-overlay", action="store_true", help="Disable main-screen gaze pointer overlay.")
    p.add_argument("--duration", type=float, default=None, help="Optional duration limit in seconds.")
    p.add_argument("--smoke-gui-ms", type=int, default=None, help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    _ensure_stdio()
    enable_dpi_awareness()
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    cfg = load_config(args.config)

    if args.mode == "gui":
        from ui.launcher import launch_control_hub

        return launch_control_hub(cfg=cfg, auto_close_ms=args.smoke_gui_ms)
    if args.mode == "calibrate":
        ok = run_calibration_mode(cfg, method=args.calib_method)
        return 0 if ok else 1
    if args.mode == "hand-preview":
        stats = run_multimodal_pipeline(
            cfg,
            dry_run=True,
            show_hud=not args.no_hud,
            hand_only=True,
            duration_sec=args.duration,
        )
        print(f"Hand preview stats: {stats}")
        return 0

    stats = run_multimodal_pipeline(
        cfg,
        dry_run=False if args.live else None,
        show_hud=not args.no_hud,
        show_screen_overlay=not args.no_screen_overlay,
        hand_only=False,
        duration_sec=args.duration,
    )
    print(f"Pipeline stats: {stats}")
    return 0
