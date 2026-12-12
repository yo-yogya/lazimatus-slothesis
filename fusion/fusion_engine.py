"""Multimodal Fusion State Machine (Section 6): temporal alignment, gaze locking, dropout safety."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.types import (
    ActionCommand,
    FSMState,
    FusionSnapshot,
    GazeSample,
    GestureEvent,
    GestureID,
    GestureState,
)


@dataclass(frozen=True, slots=True)
class FusionConfig:
    sync_window_ms: float = 200.0
    cooldown_ms: float = 320.0
    dropout_grace_ms: float = 120.0
    gaze_guided_drag: bool = False
    drag_gain_px: float = 1400.0
    wrist_adjust_gain_px: float = 900.0
    post_adjust_hold_sec: float = 3.0
    bindings: dict[str, str] | None = None

    @classmethod
    def from_dict(cls, fusion_cfg: dict[str, Any], actions_cfg: dict[str, Any]) -> "FusionConfig":
        return cls(
            sync_window_ms=float(fusion_cfg.get("sync_window_ms", 200.0)),
            cooldown_ms=float(fusion_cfg.get("cooldown_ms", 320.0)),
            dropout_grace_ms=float(fusion_cfg.get("dropout_grace_ms", 120.0)),
            gaze_guided_drag=bool(fusion_cfg.get("gaze_guided_drag", False)),
            drag_gain_px=float(fusion_cfg.get("drag_gain_px", 1400.0)),
            wrist_adjust_gain_px=float(fusion_cfg.get("wrist_adjust_gain_px", 900.0)),
            post_adjust_hold_sec=float(fusion_cfg.get("post_adjust_hold_sec", 3.0)),
            bindings=dict(actions_cfg.get("bindings", {})),
        )


DISCRETE_TRIGGERS = {
    GestureID.INDEX_PINCH_TAP,
    GestureID.MIDDLE_PINCH_TAP,
    GestureID.TWO_FINGER_SWIPE,
}


class FusionEngine:
    """Explicit FSM enforcing Gaze-to-Select, Gesture-to-Act and Midas-touch prevention.

    States: PAUSED -> IDLE_ARMED -> TARGET_LOCKED -> ACTIVE_CONTINUOUS -> COOLDOWN
    """

    def __init__(self, screen_w: int, screen_h: int, cfg: FusionConfig | None = None) -> None:
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.cfg = cfg or FusionConfig()
        self.bindings = self.cfg.bindings or {
            "G01": "toggle_armed",
            "G02": "left_click",
            "G03": "drag_move",
            "G04": "right_click",
            "G05_UP": "scroll_up",
            "G05_DOWN": "scroll_down",
            "G05_LEFT": "panel_prev",
            "G05_RIGHT": "panel_next",
            "G06": "zoom_analog",
            "G07": "dial_analog",
            "G08": "lock_gaze_spot",
        }
        self.reset()

    def reset(self, start_paused: bool = False) -> None:
        self.state = FSMState.PAUSED if start_paused else FSMState.IDLE_ARMED
        self.spot_locked: bool = False
        self.pinned_xy: tuple[int, int] | None = None
        self.locked_xy: tuple[int, int] | None = None
        self.pointer_xy: tuple[int, int] = (self.screen_w // 2, self.screen_h // 2)
        self._last_valid_gaze_xy: tuple[int, int] = (self.screen_w // 2, self.screen_h // 2)
        self._fist_adjusted: bool = False
        self._hold_until: float | None = None
        self._active_gesture: GestureID | None = None
        self._cooldown_until: float = 0.0
        self._last_hand_seen_ts: float = 0.0
        self._last_processed_gesture_ts: float = -1.0

    def _clear_spot_lock(self) -> None:
        self.spot_locked = False
        self.pinned_xy = None
        self.locked_xy = None
        self._fist_adjusted = False
        self._hold_until = None

    def hold_remaining(self, now: float) -> float:
        if self.spot_locked and self._hold_until is not None:
            return max(0.0, self._hold_until - now)
        return 0.0

    def _snapshot(
        self,
        now: float,
        gaze: GazeSample | None,
        gesture: GestureEvent | None,
        command: ActionCommand | None,
        sync_delta_ms: float,
        reason: str,
        fsm_state: FSMState | None = None,
        locked_xy: tuple[int, int] | None = None,
        pointer_xy: tuple[int, int] | None = None,
    ) -> FusionSnapshot:
        return FusionSnapshot(
            fsm_state=self.state if fsm_state is None else fsm_state,
            gaze=gaze,
            gesture=gesture,
            locked_xy=locked_xy,
            pointer_xy=self.pointer_xy if pointer_xy is None else pointer_xy,
            command=command,
            sync_delta_ms=sync_delta_ms,
            reason=reason,
            spot_locked=self.spot_locked,
            hold_remaining_sec=self.hold_remaining(now),
        )

    def toggle_pause(self) -> FSMState:
        if self.state == FSMState.PAUSED:
            self.state = FSMState.IDLE_ARMED
        else:
            self.state = FSMState.PAUSED
            self.locked_xy = self.pinned_xy if self.spot_locked else None
            self._active_gesture = None
        return self.state

    def toggle_spot_lock(self, x_px: int | None = None, y_px: int | None = None) -> tuple[bool, tuple[int, int]]:
        """Pin/unpin the last gaze spot so eyes can look away while gestures & wrist fine-tune it."""
        if not self.spot_locked:
            target = (
                self._clamp_xy(x_px, y_px)
                if (x_px is not None and y_px is not None)
                else self._last_valid_gaze_xy
            )
            self.spot_locked = True
            self.pinned_xy = target
            self.locked_xy = target
            self.pointer_xy = target
            self._fist_adjusted = False
            self._hold_until = None
            return True, target
        self._clear_spot_lock()
        self.pointer_xy = self._last_valid_gaze_xy
        return False, self.pointer_xy

    def _clamp_xy(self, x: float, y: float) -> tuple[int, int]:
        return (
            max(0, min(self.screen_w - 1, int(round(x)))),
            max(0, min(self.screen_h - 1, int(round(y)))),
        )

    def _resolve_binding(self, gid: GestureID, direction: str) -> str:
        if gid == GestureID.TWO_FINGER_SWIPE:
            return self.bindings.get(f"G05_{direction}", f"swipe_{direction.lower()}")
        code = gid.value.split("_", 1)[0]  # e.g. G02
        return self.bindings.get(code, gid.value.lower())

    def step(
        self,
        gaze: GazeSample | None,
        gesture: GestureEvent | None,
        now: float,
        external_pause: bool = False,
        physical_cursor_xy: tuple[int, int] | None = None,
    ) -> FusionSnapshot:
        """Advance FSM one step using temporally aligned gaze and gesture samples."""
        if gesture is not None and gesture.hands:
            self._last_hand_seen_ts = gesture.timestamp

        if gaze is not None and gaze.confidence > 0.0 and not gaze.is_blinking:
            self._last_valid_gaze_xy = self._clamp_xy(gaze.gaze_x, gaze.gaze_y)

        sync_delta_ms = 0.0
        streams_aligned = True
        if gaze is not None and gesture is not None:
            sync_delta_ms = abs(gaze.timestamp - gesture.timestamp) * 1000.0
            streams_aligned = sync_delta_ms <= self.cfg.sync_window_ms

        # Post-adjust stationary 3s timer expiry (unless mid-pinch / mid-drag)
        if (
            self.spot_locked
            and self._hold_until is not None
            and now >= self._hold_until
            and self.state not in (FSMState.TARGET_LOCKED, FSMState.ACTIVE_CONTINUOUS)
        ):
            self._clear_spot_lock()

        # Cooldown expiry
        if self.state == FSMState.COOLDOWN and now >= self._cooldown_until:
            self.state = FSMState.IDLE_ARMED
            self.locked_xy = self.pinned_xy if self.spot_locked else None
            self._active_gesture = None

        # External pause (only if explicitly enabled or emergency stopped)
        if external_pause:
            cmd = None
            if self.state == FSMState.ACTIVE_CONTINUOUS and self._active_gesture is not None:
                cmd = ActionCommand(
                    gesture_id=self._active_gesture,
                    action_name="cancel_continuous",
                    x_px=self.pointer_xy[0],
                    y_px=self.pointer_xy[1],
                    is_cancel=True,
                    timestamp=now,
                )
            self._active_gesture = None
            self.locked_xy = self.pinned_xy if self.spot_locked else None
            return FusionSnapshot(
                fsm_state=FSMState.PAUSED,
                gaze=gaze,
                gesture=gesture,
                locked_xy=self.locked_xy,
                pointer_xy=self.pointer_xy,
                command=cmd,
                sync_delta_ms=sync_delta_ms,
                reason="external_pause",
                spot_locked=self.spot_locked,
            )

        # Avoid duplicate edge processing on identical gesture timestamp
        is_new_gesture = (
            gesture is not None
            and gesture.timestamp > self._last_processed_gesture_ts
        )
        if is_new_gesture and gesture is not None:
            self._last_processed_gesture_ts = gesture.timestamp

        # G01 PALM_HOLD toggles PAUSED <-> IDLE_ARMED from any non-cooldown state
        if is_new_gesture and gesture is not None and gesture.name == GestureID.PALM_HOLD and gesture.state == GestureState.TRIGGER:
            cancel_cmd = None
            if self.state == FSMState.ACTIVE_CONTINUOUS and self._active_gesture is not None:
                cancel_cmd = ActionCommand(
                    gesture_id=self._active_gesture,
                    action_name="cancel_continuous",
                    x_px=self.pointer_xy[0],
                    y_px=self.pointer_xy[1],
                    is_cancel=True,
                    timestamp=now,
                )
            if self._hold_until is not None:
                self._clear_spot_lock()
            new_state = self.toggle_pause()
            return self._snapshot(
                now,
                gaze,
                gesture,
                cancel_cmd,
                sync_delta_ms,
                "palm_clutch_toggle",
                fsm_state=new_state,
                locked_xy=self.locked_xy,
            )

        # In PAUSED state, emit zero commands (rule: zero triggers while paused)
        if self.state == FSMState.PAUSED:
            return FusionSnapshot(
                fsm_state=FSMState.PAUSED,
                gaze=gaze,
                gesture=gesture,
                locked_xy=self.pinned_xy if self.spot_locked else None,
                pointer_xy=self.pointer_xy,
                command=None,
                sync_delta_ms=sync_delta_ms,
                reason="paused",
                spot_locked=self.spot_locked,
            )

        # Keep pointer synced: pinned spot (adjusted by wrist or physical mouse) vs real-time gaze/mouse
        is_fist_adjust = (
            is_new_gesture
            and gesture is not None
            and gesture.name == GestureID.FIST_HOLD
            and gesture.state in (GestureState.TRIGGER, GestureState.ACTIVE)
        )
        if self.spot_locked and self.pinned_xy is not None:
            if physical_cursor_xy is not None and not is_fist_adjust and self.state != FSMState.ACTIVE_CONTINUOUS:
                self.pinned_xy = self._clamp_xy(physical_cursor_xy[0], physical_cursor_xy[1])
            self.locked_xy = self.pinned_xy
            if self.state in (FSMState.IDLE_ARMED, FSMState.COOLDOWN, FSMState.TARGET_LOCKED):
                self.pointer_xy = self.pinned_xy
        elif self.state in (FSMState.IDLE_ARMED, FSMState.COOLDOWN):
            if physical_cursor_xy is not None:
                self.pointer_xy = self._clamp_xy(physical_cursor_xy[0], physical_cursor_xy[1])
            elif gaze is not None and gaze.confidence > 0.0 and not gaze.is_blinking:
                self.pointer_xy = self._clamp_xy(gaze.gaze_x, gaze.gaze_y)

        if self.state == FSMState.COOLDOWN:
            return self._snapshot(
                now,
                gaze,
                gesture,
                None,
                sync_delta_ms,
                "cooldown",
                locked_xy=self.pinned_xy if self.spot_locked else None,
            )

        # Dropout safety during ACTIVE_CONTINUOUS or TARGET_LOCKED
        if self.state in (FSMState.TARGET_LOCKED, FSMState.ACTIVE_CONTINUOUS):
            hand_lost = (
                gesture is None
                or (not gesture.hands and (now - self._last_hand_seen_ts) * 1000.0 > self.cfg.dropout_grace_ms)
                or (is_new_gesture and gesture.state == GestureState.CANCEL)
            )
            if hand_lost:
                was_cont = self.state == FSMState.ACTIVE_CONTINUOUS and self._active_gesture is not None
                gid = self._active_gesture or GestureID.NONE
                self.state = FSMState.IDLE_ARMED
                self.locked_xy = self.pinned_xy if self.spot_locked else None
                if self.spot_locked and self.pinned_xy is not None:
                    self.pointer_xy = self.pinned_xy
                self._active_gesture = None
                cmd = (
                    ActionCommand(
                        gesture_id=gid,
                        action_name="cancel_continuous",
                        x_px=self.pointer_xy[0],
                        y_px=self.pointer_xy[1],
                        is_cancel=True,
                        timestamp=now,
                    )
                    if was_cont
                    else None
                )
                return FusionSnapshot(
                    fsm_state=self.state,
                    gaze=gaze,
                    gesture=gesture,
                    locked_xy=self.locked_xy,
                    pointer_xy=self.pointer_xy,
                    command=cmd,
                    sync_delta_ms=sync_delta_ms,
                    reason="dropout_cancel",
                    spot_locked=self.spot_locked,
                )

        if not is_new_gesture or gesture is None or gesture.name == GestureID.NONE:
            return self._snapshot(
                now,
                gaze,
                gesture,
                None,
                sync_delta_ms,
                "waiting",
                locked_xy=self.locked_xy,
            )

        # G08 FIST_HOLD: Lock/Unlock last gaze spot + Closed-Wrist cursor adjustment (replaces abort/cancel)
        if gesture.name == GestureID.FIST_HOLD:
            if gesture.state == GestureState.TRIGGER:
                was_cont = self.state == FSMState.ACTIVE_CONTINUOUS and self._active_gesture is not None
                self.state = FSMState.IDLE_ARMED
                self._active_gesture = None
                locked_now, target_xy = self.toggle_spot_lock(
                    self._last_valid_gaze_xy[0],
                    self._last_valid_gaze_xy[1],
                )
                cmd = ActionCommand(
                    gesture_id=GestureID.FIST_HOLD,
                    action_name=self._resolve_binding(GestureID.FIST_HOLD, ""),
                    x_px=target_xy[0],
                    y_px=target_xy[1],
                    direction="LOCK" if locked_now else "UNLOCK",
                    is_cancel=False,
                    timestamp=now,
                    metadata={"locked": locked_now, "release_drag": was_cont},
                )
                return FusionSnapshot(
                    fsm_state=self.state,
                    gaze=gaze,
                    gesture=gesture,
                    locked_xy=self.locked_xy,
                    pointer_xy=self.pointer_xy,
                    command=cmd,
                    sync_delta_ms=sync_delta_ms,
                    reason="fist_lock_spot" if locked_now else "fist_unlock_spot",
                    spot_locked=self.spot_locked,
                )

            if gesture.state == GestureState.ACTIVE:
                if self.spot_locked:
                    bx, by = self.pinned_xy or self.pointer_xy
                    nx, ny = self._clamp_xy(
                        bx + gesture.delta_xy[0] * self.cfg.wrist_adjust_gain_px,
                        by + gesture.delta_xy[1] * self.cfg.wrist_adjust_gain_px,
                    )
                    changed = (nx, ny) != (bx, by)
                    if changed:
                        self._fist_adjusted = True
                        self._hold_until = None
                    self.pinned_xy = (nx, ny)
                    self.locked_xy = (nx, ny)
                    self.pointer_xy = (nx, ny)
                    cmd = (
                        ActionCommand(
                            gesture_id=GestureID.FIST_HOLD,
                            action_name="wrist_adjust_cursor",
                            x_px=nx,
                            y_px=ny,
                            delta_xy=gesture.delta_xy,
                            is_continuous_update=True,
                            timestamp=now,
                        )
                        if changed
                        else None
                    )
                    return self._snapshot(
                        now,
                        gaze,
                        gesture,
                        cmd,
                        sync_delta_ms,
                        "wrist_adjust",
                        locked_xy=self.locked_xy,
                    )
                return self._snapshot(
                    now, gaze, gesture, None, sync_delta_ms, "fist_unlocked_hold", locked_xy=self.locked_xy
                )

            if gesture.state == GestureState.RELEASE:
                if self.spot_locked and self._fist_adjusted:
                    self._hold_until = now + self.cfg.post_adjust_hold_sec
                    self._fist_adjusted = False
                self.locked_xy = self.pinned_xy if self.spot_locked else None
                if self.spot_locked and self.pinned_xy is not None:
                    self.pointer_xy = self.pinned_xy
                return self._snapshot(
                    now,
                    gaze,
                    gesture,
                    None,
                    sync_delta_ms,
                    "fist_release_hold" if self._hold_until is not None else "fist_release",
                    locked_xy=self.locked_xy,
                )

        if not streams_aligned and self.state == FSMState.IDLE_ARMED and not self.spot_locked:
            return FusionSnapshot(
                fsm_state=self.state,
                gaze=gaze,
                gesture=gesture,
                locked_xy=self.locked_xy,
                pointer_xy=self.pointer_xy,
                command=None,
                sync_delta_ms=sync_delta_ms,
                reason="desync_drop",
                spot_locked=self.spot_locked,
            )

        # IDLE_ARMED -> TARGET_LOCKED (on gesture ONSET, freeze target or keep pinned spot!)
        if self.state == FSMState.IDLE_ARMED:
            if gesture.state == GestureState.ONSET:
                if self.spot_locked and self.pinned_xy is not None:
                    self.locked_xy = self.pinned_xy
                elif physical_cursor_xy is not None:
                    self.locked_xy = self._clamp_xy(physical_cursor_xy[0], physical_cursor_xy[1])
                elif gaze is not None and gaze.confidence > 0.0:
                    self.locked_xy = self._clamp_xy(gaze.gaze_x, gaze.gaze_y)
                else:
                    self.locked_xy = self.pointer_xy
                self.pointer_xy = self.locked_xy
                self._active_gesture = gesture.name
                if gesture.name == GestureID.TWO_HAND_SPREAD:
                    self.state = FSMState.ACTIVE_CONTINUOUS
                    cmd = ActionCommand(
                        gesture_id=GestureID.TWO_HAND_SPREAD,
                        action_name=self._resolve_binding(GestureID.TWO_HAND_SPREAD, ""),
                        x_px=self.locked_xy[0],
                        y_px=self.locked_xy[1],
                        is_continuous_start=True,
                        timestamp=now,
                    )
                    return FusionSnapshot(
                        fsm_state=self.state,
                        gaze=gaze,
                        gesture=gesture,
                        locked_xy=self.locked_xy,
                        pointer_xy=self.pointer_xy,
                        command=cmd,
                        sync_delta_ms=sync_delta_ms,
                        reason="bimanual_onset",
                        spot_locked=self.spot_locked,
                    )
                self.state = FSMState.TARGET_LOCKED
                return FusionSnapshot(
                    fsm_state=self.state,
                    gaze=gaze,
                    gesture=gesture,
                    locked_xy=self.locked_xy,
                    pointer_xy=self.pointer_xy,
                    command=None,
                    sync_delta_ms=sync_delta_ms,
                    reason="target_locked",
                    spot_locked=self.spot_locked,
                )

            # Direct dynamic trigger without prior ONSET (G05 TWO_FINGER_SWIPE)
            if gesture.state == GestureState.TRIGGER and gesture.name in DISCRETE_TRIGGERS:
                if self.spot_locked and self.pinned_xy is not None:
                    tx, ty = self.pinned_xy
                elif physical_cursor_xy is not None:
                    tx, ty = self._clamp_xy(physical_cursor_xy[0], physical_cursor_xy[1])
                elif gaze and gaze.confidence > 0:
                    tx, ty = self._clamp_xy(gaze.gaze_x, gaze.gaze_y)
                else:
                    tx, ty = self.pointer_xy
                self.pointer_xy = (tx, ty)
                self.state = FSMState.COOLDOWN
                self._cooldown_until = now + self.cfg.cooldown_ms / 1000.0
                if self._hold_until is not None:
                    self._clear_spot_lock()
                cmd = ActionCommand(
                    gesture_id=gesture.name,
                    action_name=self._resolve_binding(gesture.name, gesture.direction),
                    x_px=tx,
                    y_px=ty,
                    analog_value=gesture.analog_value,
                    direction=gesture.direction,
                    delta_xy=gesture.delta_xy,
                    timestamp=now,
                )
                return self._snapshot(
                    now,
                    gaze,
                    gesture,
                    cmd,
                    sync_delta_ms,
                    "discrete_trigger",
                    locked_xy=self.pinned_xy if self.spot_locked else (tx, ty),
                )

        # TARGET_LOCKED: keep gaze frozen; emit discrete trigger or upgrade to ACTIVE_CONTINUOUS
        elif self.state == FSMState.TARGET_LOCKED:
            tx, ty = self.locked_xy or self.pointer_xy
            if gesture.state == GestureState.TRIGGER and gesture.name in DISCRETE_TRIGGERS:
                self.state = FSMState.COOLDOWN
                self._cooldown_until = now + self.cfg.cooldown_ms / 1000.0
                if self._hold_until is not None:
                    self._clear_spot_lock()
                else:
                    self.locked_xy = self.pinned_xy if self.spot_locked else None
                self._active_gesture = None
                cmd = ActionCommand(
                    gesture_id=gesture.name,
                    action_name=self._resolve_binding(gesture.name, gesture.direction),
                    x_px=tx,
                    y_px=ty,
                    analog_value=gesture.analog_value,
                    direction=gesture.direction,
                    delta_xy=gesture.delta_xy,
                    timestamp=now,
                )
                return self._snapshot(
                    now,
                    gaze,
                    gesture,
                    cmd,
                    sync_delta_ms,
                    "locked_trigger",
                    locked_xy=self.pinned_xy if self.spot_locked else (tx, ty),
                    pointer_xy=(tx, ty),
                )

            if gesture.state == GestureState.ACTIVE and gesture.name in (
                GestureID.INDEX_PINCH_DRAG,
                GestureID.PINCH_WRIST_ROLL,
                GestureID.TWO_HAND_SPREAD,
            ):
                self.state = FSMState.ACTIVE_CONTINUOUS
                self._active_gesture = gesture.name
                cmd = ActionCommand(
                    gesture_id=gesture.name,
                    action_name=self._resolve_binding(gesture.name, gesture.direction),
                    x_px=tx,
                    y_px=ty,
                    analog_value=gesture.analog_value,
                    direction=gesture.direction,
                    delta_xy=gesture.delta_xy,
                    is_continuous_start=True,
                    timestamp=now,
                )
                return FusionSnapshot(
                    fsm_state=self.state,
                    gaze=gaze,
                    gesture=gesture,
                    locked_xy=(tx, ty),
                    pointer_xy=(tx, ty),
                    command=cmd,
                    sync_delta_ms=sync_delta_ms,
                    reason="continuous_start",
                    spot_locked=self.spot_locked,
                )

        # ACTIVE_CONTINUOUS: stream drag / roll / spread updates until RELEASE
        elif self.state == FSMState.ACTIVE_CONTINUOUS:
            if gesture.state == GestureState.RELEASE:
                tx, ty = self.pointer_xy
                gid = self._active_gesture or gesture.name
                self.state = FSMState.COOLDOWN
                self._cooldown_until = now + (self.cfg.cooldown_ms * 0.6) / 1000.0
                if self._hold_until is not None:
                    self._clear_spot_lock()
                elif self.spot_locked:
                    if gid == GestureID.INDEX_PINCH_DRAG:
                        self.pinned_xy = (tx, ty)
                    self.locked_xy = self.pinned_xy
                else:
                    self.locked_xy = None
                self._active_gesture = None
                cmd = ActionCommand(
                    gesture_id=gid,
                    action_name=self._resolve_binding(gid, gesture.direction),
                    x_px=tx,
                    y_px=ty,
                    is_continuous_end=True,
                    timestamp=now,
                )
                return self._snapshot(
                    now,
                    gaze,
                    gesture,
                    cmd,
                    sync_delta_ms,
                    "continuous_release",
                    locked_xy=self.locked_xy,
                    pointer_xy=(tx, ty),
                )

            if gesture.state == GestureState.ACTIVE:
                if gesture.name == GestureID.INDEX_PINCH_DRAG:
                    if self.cfg.gaze_guided_drag and gaze is not None and gaze.confidence > 0.0:
                        self.pointer_xy = self._clamp_xy(gaze.gaze_x, gaze.gaze_y)
                    else:
                        nx = self.pointer_xy[0] + gesture.delta_xy[0] * self.cfg.drag_gain_px
                        ny = self.pointer_xy[1] + gesture.delta_xy[1] * self.cfg.drag_gain_px
                        self.pointer_xy = self._clamp_xy(nx, ny)
                tx, ty = self.pointer_xy
                cmd = ActionCommand(
                    gesture_id=gesture.name,
                    action_name=self._resolve_binding(gesture.name, gesture.direction),
                    x_px=tx,
                    y_px=ty,
                    analog_value=gesture.analog_value,
                    direction=gesture.direction,
                    delta_xy=gesture.delta_xy,
                    is_continuous_update=True,
                    timestamp=now,
                )
                return FusionSnapshot(
                    fsm_state=self.state,
                    gaze=gaze,
                    gesture=gesture,
                    locked_xy=self.locked_xy,
                    pointer_xy=(tx, ty),
                    command=cmd,
                    sync_delta_ms=sync_delta_ms,
                    reason="continuous_update",
                    spot_locked=self.spot_locked,
                )

        return self._snapshot(
            now, gaze, gesture, None, sync_delta_ms, "noop", locked_xy=self.locked_xy
        )
