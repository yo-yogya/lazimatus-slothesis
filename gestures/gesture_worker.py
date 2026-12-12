"""Complex 8-command gesture recognizer & MediaPipe Hand Landmarker worker (Sections 3 & 5)."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path
import queue
import threading
import time
from typing import Any, Sequence

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from core.config_loader import resolve_asset_path
from core.types import FramePacket, GestureEvent, GestureID, GestureState, NormalizedHand
from gestures.normalizer import HandNormalizer

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class GestureThresholds:
    """Configurable thresholds loaded from config.yaml."""

    min_hand_confidence: float = 0.60
    trajectory_buffer_size: int = 20
    pinch_threshold: float = 0.30
    pinch_release_threshold: float = 0.44
    palm_hold_ms: float = 500.0
    palm_max_speed: float = 1.60
    index_tap_max_ms: float = 350.0
    index_drag_hold_ms: float = 350.0
    middle_tap_max_ms: float = 400.0
    swipe_window_ms: float = 300.0
    swipe_threshold: float = 0.42
    two_hand_spread_deadzone: float = 0.025
    wrist_roll_deadzone_deg: float = 3.5
    fist_hold_ms: float = 500.0
    fist_wrist_deadzone: float = 0.004

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GestureThresholds":
        return cls(
            min_hand_confidence=float(d.get("min_hand_confidence", 0.60)),
            trajectory_buffer_size=int(d.get("trajectory_buffer_size", 20)),
            pinch_threshold=float(d.get("pinch_threshold", 0.30)),
            pinch_release_threshold=float(d.get("pinch_release_threshold", 0.44)),
            palm_hold_ms=float(d.get("palm_hold_ms", 500.0)),
            palm_max_speed=float(d.get("palm_max_speed", 1.60)),
            index_tap_max_ms=float(d.get("index_tap_max_ms", 350.0)),
            index_drag_hold_ms=float(d.get("index_drag_hold_ms", 350.0)),
            middle_tap_max_ms=float(d.get("middle_tap_max_ms", 400.0)),
            swipe_window_ms=float(d.get("swipe_window_ms", 300.0)),
            swipe_threshold=float(d.get("swipe_threshold", 0.42)),
            two_hand_spread_deadzone=float(d.get("two_hand_spread_deadzone", 0.025)),
            wrist_roll_deadzone_deg=float(d.get("wrist_roll_deadzone_deg", 3.5)),
            fist_hold_ms=float(d.get("fist_hold_ms", 500.0)),
            fist_wrist_deadzone=float(d.get("fist_wrist_deadzone", 0.004)),
        )


def correct_handedness(raw_label: str, is_mirrored: bool) -> str:
    if not is_mirrored:
        return raw_label
    low = raw_label.strip().lower()
    if low == "left":
        return "Right"
    if low == "right":
        return "Left"
    return raw_label


class GestureClassifier:
    """Stateful classifier implementing G01..G08 over normalized hands & 20-frame buffers."""

    def __init__(self, thresholds: GestureThresholds | None = None) -> None:
        self.cfg = thresholds or GestureThresholds()
        self.normalizer = HandNormalizer(buffer_size=self.cfg.trajectory_buffer_size)
        self.reset()

    def reset(self) -> None:
        # G01 PALM_HOLD
        self._palm_start_t: float | None = None
        self._palm_fired = False

        # G08 FIST_HOLD (spot lock toggle + closed-wrist cursor adjustment)
        self._fist_start_t: float | None = None
        self._fist_fired = False
        self._fist_prev_wrist: tuple[float, float] = (0.0, 0.0)

        # G02 / G03 / G07 index pinch state
        self._idx_pinching = False
        self._idx_start_t: float = 0.0
        self._idx_start_wrist: tuple[float, float] = (0.0, 0.0)
        self._idx_prev_wrist: tuple[float, float] = (0.0, 0.0)
        self._idx_roll_accum: float = 0.0
        self._idx_mode: str = "pending"  # pending | drag | roll

        # G04 middle pinch state
        self._mid_pinching = False
        self._mid_start_t: float = 0.0

        # G05 swipe refractory
        self._last_swipe_t: float = -1e9

        # G06 bimanual spread
        self._bimanual_active = False
        self._prev_inter_dist: float | None = None

    def _pick_primary_hand(self, hands: Sequence[NormalizedHand]) -> NormalizedHand | None:
        if not hands:
            return None
        for h in hands:
            if h.handedness.lower() == "right":
                return h
        return max(hands, key=lambda h: h.confidence)

    def _check_two_hand_spread(
        self,
        hands: Sequence[NormalizedHand],
        timestamp: float,
    ) -> GestureEvent | None:
        if len(hands) < 2:
            if self._bimanual_active:
                self._bimanual_active = False
                self._prev_inter_dist = None
                return GestureEvent(
                    name=GestureID.TWO_HAND_SPREAD,
                    hand="Bimanual",
                    state=GestureState.CANCEL,
                    analog_value=0.0,
                    direction="",
                    delta_xy=(0.0, 0.0),
                    confidence=0.0,
                    timestamp=timestamp,
                    hands=tuple(hands),
                )
            return None

        h1, h2 = hands[0], hands[1]
        thr = self.cfg.pinch_release_threshold if self._bimanual_active else self.cfg.pinch_threshold
        both_pinch = (
            h1.pinch_distances["index"] < thr
            and h2.pinch_distances["index"] < thr
            and not h1.curled["middle"]
            and not h2.curled["middle"]
        )
        if both_pinch:
            avg_scale = 0.5 * (h1.palm_scale + h2.palm_scale)
            inter_d = math.hypot(h1.wrist_xy[0] - h2.wrist_xy[0], h1.wrist_xy[1] - h2.wrist_xy[1]) / max(avg_scale, 1e-6)
            conf = min(h1.confidence, h2.confidence)
            if not self._bimanual_active:
                self._bimanual_active = True
                self._prev_inter_dist = inter_d
                # Cancel any single-hand pending pinch cleanly
                self._idx_pinching = False
                self._idx_mode = "pending"
                return GestureEvent(
                    name=GestureID.TWO_HAND_SPREAD,
                    hand="Bimanual",
                    state=GestureState.ONSET,
                    analog_value=0.0,
                    direction="",
                    delta_xy=(0.0, 0.0),
                    confidence=conf,
                    timestamp=timestamp,
                    hands=tuple(hands),
                )
            delta_d = inter_d - (self._prev_inter_dist if self._prev_inter_dist is not None else inter_d)
            self._prev_inter_dist = inter_d
            analog = delta_d if abs(delta_d) >= self.cfg.two_hand_spread_deadzone else 0.0
            direction = "OUT" if analog > 0 else ("IN" if analog < 0 else "")
            return GestureEvent(
                name=GestureID.TWO_HAND_SPREAD,
                hand="Bimanual",
                state=GestureState.ACTIVE,
                analog_value=analog,
                direction=direction,
                delta_xy=(0.0, 0.0),
                confidence=conf,
                timestamp=timestamp,
                hands=tuple(hands),
            )

        if self._bimanual_active:
            self._bimanual_active = False
            self._prev_inter_dist = None
            return GestureEvent(
                name=GestureID.TWO_HAND_SPREAD,
                hand="Bimanual",
                state=GestureState.RELEASE,
                analog_value=0.0,
                direction="",
                delta_xy=(0.0, 0.0),
                confidence=min(h1.confidence, h2.confidence),
                timestamp=timestamp,
                hands=tuple(hands),
            )
        return None

    def _detect_swipe(self, hand: NormalizedHand, timestamp: float) -> GestureEvent | None:
        # Index + middle extended; ring + pinky curled; not pinching
        pose_ok = (
            hand.extended["index"]
            and hand.extended["middle"]
            and hand.curled["ring"]
            and hand.curled["pinky"]
            and hand.pinch_distances["index"] > self.cfg.pinch_release_threshold
            and hand.pinch_distances["middle"] > self.cfg.pinch_release_threshold
        )
        if not pose_ok:
            return None
        if (timestamp - self._last_swipe_t) * 1000.0 < 350.0:
            return None

        hist = self.normalizer.get_history(hand.handedness)
        if len(hist) < 3:
            return None

        win_sec = self.cfg.swipe_window_ms / 1000.0
        ref = None
        for sample in hist:
            if (timestamp - sample.timestamp) <= win_sec:
                ref = sample
                break
        if ref is None or ref is hist[-1]:
            return None

        dx = (hand.wrist_xy[0] - ref.wrist_xy[0]) / max(hand.palm_scale, 1e-6)
        dy = (hand.wrist_xy[1] - ref.wrist_xy[1]) / max(hand.palm_scale, 1e-6)
        dist = math.hypot(dx, dy)
        if dist < self.cfg.swipe_threshold:
            return None

        self._last_swipe_t = timestamp
        if abs(dx) >= abs(dy):
            direction = "RIGHT" if dx > 0 else "LEFT"
        else:
            direction = "DOWN" if dy > 0 else "UP"
        dt = max(timestamp - ref.timestamp, 1e-3)
        return GestureEvent(
            name=GestureID.TWO_FINGER_SWIPE,
            hand=hand.handedness,
            state=GestureState.TRIGGER,
            analog_value=dist / dt,
            direction=direction,
            delta_xy=(dx, dy),
            confidence=hand.confidence,
            timestamp=timestamp,
            hands=(hand,),
        )

    def process_raw_hands(
        self,
        raw_hands: Sequence[tuple[str, float, Sequence[tuple[float, float, float]]]],
        timestamp: float,
    ) -> GestureEvent:
        """Process raw (handedness, confidence, 21-landmark list) observations."""
        valid_hands: list[NormalizedHand] = []
        seen_names = set()
        for handedness, conf, lms in raw_hands:
            if conf < self.cfg.min_hand_confidence or len(lms) < 21:
                continue
            nh = self.normalizer.normalize(lms, handedness, conf, timestamp)
            if nh.palm_scale < 0.03:
                continue
            valid_hands.append(nh)
            seen_names.add(handedness)

        for old_name in list(self.normalizer._history.keys()):
            if old_name not in seen_names:
                self.normalizer.clear_hand(old_name)

        if not valid_hands:
            # Dropout safety: cancel active continuous actions cleanly
            cancelled = None
            if self._bimanual_active:
                self._bimanual_active = False
                self._prev_inter_dist = None
                cancelled = GestureEvent(GestureID.TWO_HAND_SPREAD, "Bimanual", GestureState.CANCEL, 0.0, "", (0.0, 0.0), 0.0, timestamp)
            elif self._idx_pinching and self._idx_mode in ("drag", "roll"):
                gid = GestureID.INDEX_PINCH_DRAG if self._idx_mode == "drag" else GestureID.PINCH_WRIST_ROLL
                cancelled = GestureEvent(gid, "Unknown", GestureState.CANCEL, 0.0, "", (0.0, 0.0), 0.0, timestamp)
            self._idx_pinching = False
            self._idx_mode = "pending"
            self._mid_pinching = False
            self._palm_start_t = None
            self._palm_fired = False
            self._fist_start_t = None
            self._fist_fired = False
            return cancelled or GestureEvent(GestureID.NONE, "None", GestureState.NONE, 0.0, "", (0.0, 0.0), 0.0, timestamp)

        # G06: Bimanual two-hand spread takes priority when both hands pinch
        bimanual_ev = self._check_two_hand_spread(valid_hands, timestamp)
        if bimanual_ev is not None:
            return bimanual_ev

        hand = self._pick_primary_hand(valid_hands)
        assert hand is not None
        hands_tuple = tuple(valid_hands)

        # G08: FIST_HOLD (all 4 fingers curled >= 500 ms -> lock/unlock spot, then track closed wrist)
        is_fist = (
            hand.curled["index"]
            and hand.curled["middle"]
            and hand.curled["ring"]
            and hand.curled["pinky"]
        )
        if is_fist:
            if self._fist_start_t is None:
                self._fist_start_t = timestamp
                self._fist_fired = False
                self._fist_prev_wrist = hand.wrist_xy
            held_ms = (timestamp - self._fist_start_t) * 1000.0
            # While fist is forming/held, suppress false pinches
            self._idx_pinching = False
            self._idx_mode = "pending"
            self._mid_pinching = False
            if held_ms >= self.cfg.fist_hold_ms:
                if not self._fist_fired:
                    self._fist_fired = True
                    self._fist_prev_wrist = hand.wrist_xy
                    return GestureEvent(
                        name=GestureID.FIST_HOLD,
                        hand=hand.handedness,
                        state=GestureState.TRIGGER,
                        analog_value=held_ms / 1000.0,
                        direction="",
                        delta_xy=(0.0, 0.0),
                        confidence=hand.confidence,
                        timestamp=timestamp,
                        hands=hands_tuple,
                    )
                dx_step = (hand.wrist_xy[0] - self._fist_prev_wrist[0]) / max(hand.palm_scale, 1e-6)
                dy_step = (hand.wrist_xy[1] - self._fist_prev_wrist[1]) / max(hand.palm_scale, 1e-6)
                self._fist_prev_wrist = hand.wrist_xy
                if math.hypot(dx_step, dy_step) < self.cfg.fist_wrist_deadzone:
                    dx_step, dy_step = 0.0, 0.0
                return GestureEvent(
                    name=GestureID.FIST_HOLD,
                    hand=hand.handedness,
                    state=GestureState.ACTIVE,
                    analog_value=held_ms / 1000.0,
                    direction="",
                    delta_xy=(dx_step, dy_step),
                    confidence=hand.confidence,
                    timestamp=timestamp,
                    hands=hands_tuple,
                )
            return GestureEvent(GestureID.NONE, hand.handedness, GestureState.NONE, 0.0, "", (0.0, 0.0), hand.confidence, timestamp, hands_tuple)
        else:
            was_fired = self._fist_fired
            self._fist_start_t = None
            self._fist_fired = False
            if was_fired:
                return GestureEvent(
                    name=GestureID.FIST_HOLD,
                    hand=hand.handedness,
                    state=GestureState.RELEASE,
                    analog_value=0.0,
                    direction="",
                    delta_xy=(0.0, 0.0),
                    confidence=hand.confidence,
                    timestamp=timestamp,
                    hands=hands_tuple,
                )

        # G01: PALM_HOLD (all 5 fingers extended + low wrist velocity >= 500 ms)
        speed = math.hypot(hand.wrist_velocity[0], hand.wrist_velocity[1])
        all_five_ext = all(hand.extended[k] for k in ("thumb", "index", "middle", "ring", "pinky"))
        if all_five_ext and speed <= self.cfg.palm_max_speed:
            if self._palm_start_t is None:
                self._palm_start_t = timestamp
                self._palm_fired = False
            held_ms = (timestamp - self._palm_start_t) * 1000.0
            if held_ms >= self.cfg.palm_hold_ms and not self._palm_fired:
                self._palm_fired = True
                return GestureEvent(
                    name=GestureID.PALM_HOLD,
                    hand=hand.handedness,
                    state=GestureState.TRIGGER,
                    analog_value=held_ms / 1000.0,
                    direction="",
                    delta_xy=(0.0, 0.0),
                    confidence=hand.confidence,
                    timestamp=timestamp,
                    hands=hands_tuple,
                )
        else:
            self._palm_start_t = None
            self._palm_fired = False

        # G02 / G03 / G07: Index pinch tap / drag / wrist roll
        idx_d = hand.pinch_distances["index"]
        mid_d = hand.pinch_distances["middle"]

        if not self._idx_pinching:
            if (
                not self._mid_pinching
                and idx_d < self.cfg.pinch_threshold
                and mid_d > self.cfg.pinch_threshold + 0.04
            ):
                self._idx_pinching = True
                self._idx_start_t = timestamp
                self._idx_start_wrist = hand.wrist_xy
                self._idx_prev_wrist = hand.wrist_xy
                self._idx_roll_accum = 0.0
                self._idx_mode = "pending"
                return GestureEvent(
                    name=GestureID.INDEX_PINCH_TAP,
                    hand=hand.handedness,
                    state=GestureState.ONSET,
                    analog_value=idx_d,
                    direction="",
                    delta_xy=(0.0, 0.0),
                    confidence=hand.confidence,
                    timestamp=timestamp,
                    hands=hands_tuple,
                )
        else:
            held_ms = (timestamp - self._idx_start_t) * 1000.0
            if idx_d >= self.cfg.pinch_release_threshold:
                mode = self._idx_mode
                self._idx_pinching = False
                self._idx_mode = "pending"
                if mode == "drag":
                    return GestureEvent(
                        name=GestureID.INDEX_PINCH_DRAG,
                        hand=hand.handedness,
                        state=GestureState.RELEASE,
                        analog_value=held_ms / 1000.0,
                        direction="",
                        delta_xy=(0.0, 0.0),
                        confidence=hand.confidence,
                        timestamp=timestamp,
                        hands=hands_tuple,
                    )
                if mode == "roll":
                    return GestureEvent(
                        name=GestureID.PINCH_WRIST_ROLL,
                        hand=hand.handedness,
                        state=GestureState.RELEASE,
                        analog_value=0.0,
                        direction="",
                        delta_xy=(0.0, 0.0),
                        confidence=hand.confidence,
                        timestamp=timestamp,
                        hands=hands_tuple,
                    )
                if held_ms <= self.cfg.index_tap_max_ms:
                    return GestureEvent(
                        name=GestureID.INDEX_PINCH_TAP,
                        hand=hand.handedness,
                        state=GestureState.TRIGGER,
                        analog_value=held_ms / 1000.0,
                        direction="",
                        delta_xy=(0.0, 0.0),
                        confidence=hand.confidence,
                        timestamp=timestamp,
                        hands=hands_tuple,
                    )
                return GestureEvent(
                    name=GestureID.INDEX_PINCH_TAP,
                    hand=hand.handedness,
                    state=GestureState.CANCEL,
                    analog_value=held_ms / 1000.0,
                    direction="",
                    delta_xy=(0.0, 0.0),
                    confidence=hand.confidence,
                    timestamp=timestamp,
                    hands=hands_tuple,
                )

            # Still pinching: track wrist translation & wrist roll
            dx_step = (hand.wrist_xy[0] - self._idx_prev_wrist[0]) / max(hand.palm_scale, 1e-6)
            dy_step = (hand.wrist_xy[1] - self._idx_prev_wrist[1]) / max(hand.palm_scale, 1e-6)
            self._idx_prev_wrist = hand.wrist_xy

            total_trans = math.hypot(
                (hand.wrist_xy[0] - self._idx_start_wrist[0]) / max(hand.palm_scale, 1e-6),
                (hand.wrist_xy[1] - self._idx_start_wrist[1]) / max(hand.palm_scale, 1e-6),
            )
            self._idx_roll_accum += hand.roll_delta_deg

            if self._idx_mode == "pending" and held_ms >= self.cfg.index_drag_hold_ms:
                if abs(self._idx_roll_accum) >= 10.0 and total_trans < 0.25:
                    self._idx_mode = "roll"
                else:
                    self._idx_mode = "drag"

            if self._idx_mode == "roll":
                analog_roll = hand.roll_delta_deg if abs(hand.roll_delta_deg) >= self.cfg.wrist_roll_deadzone_deg else 0.0
                return GestureEvent(
                    name=GestureID.PINCH_WRIST_ROLL,
                    hand=hand.handedness,
                    state=GestureState.ACTIVE,
                    analog_value=analog_roll,
                    direction="CW" if analog_roll > 0 else ("CCW" if analog_roll < 0 else ""),
                    delta_xy=(0.0, 0.0),
                    confidence=hand.confidence,
                    timestamp=timestamp,
                    hands=hands_tuple,
                )

            if self._idx_mode == "drag":
                return GestureEvent(
                    name=GestureID.INDEX_PINCH_DRAG,
                    hand=hand.handedness,
                    state=GestureState.ACTIVE,
                    analog_value=total_trans,
                    direction="",
                    delta_xy=(dx_step, dy_step),
                    confidence=hand.confidence,
                    timestamp=timestamp,
                    hands=hands_tuple,
                )

            return GestureEvent(
                name=GestureID.INDEX_PINCH_TAP,
                hand=hand.handedness,
                state=GestureState.ACTIVE,
                analog_value=idx_d,
                direction="",
                delta_xy=(0.0, 0.0),
                confidence=hand.confidence,
                timestamp=timestamp,
                hands=hands_tuple,
            )

        # G04: Middle pinch tap (middle-thumb < T_pinch; index extended)
        if not self._mid_pinching:
            if mid_d < self.cfg.pinch_threshold and hand.extended["index"]:
                self._mid_pinching = True
                self._mid_start_t = timestamp
                return GestureEvent(
                    name=GestureID.MIDDLE_PINCH_TAP,
                    hand=hand.handedness,
                    state=GestureState.ONSET,
                    analog_value=mid_d,
                    direction="",
                    delta_xy=(0.0, 0.0),
                    confidence=hand.confidence,
                    timestamp=timestamp,
                    hands=hands_tuple,
                )
        else:
            held_ms = (timestamp - self._mid_start_t) * 1000.0
            if mid_d >= self.cfg.pinch_release_threshold:
                self._mid_pinching = False
                state = GestureState.TRIGGER if held_ms <= self.cfg.middle_tap_max_ms else GestureState.CANCEL
                return GestureEvent(
                    name=GestureID.MIDDLE_PINCH_TAP,
                    hand=hand.handedness,
                    state=state,
                    analog_value=held_ms / 1000.0,
                    direction="",
                    delta_xy=(0.0, 0.0),
                    confidence=hand.confidence,
                    timestamp=timestamp,
                    hands=hands_tuple,
                )
            return GestureEvent(
                name=GestureID.MIDDLE_PINCH_TAP,
                hand=hand.handedness,
                state=GestureState.ACTIVE,
                analog_value=mid_d,
                direction="",
                delta_xy=(0.0, 0.0),
                confidence=hand.confidence,
                timestamp=timestamp,
                hands=hands_tuple,
            )

        # G05: Two-finger dynamic swipe
        swipe_ev = self._detect_swipe(hand, timestamp)
        if swipe_ev is not None:
            return swipe_ev

        return GestureEvent(
            name=GestureID.NONE,
            hand=hand.handedness,
            state=GestureState.NONE,
            analog_value=0.0,
            direction="",
            delta_xy=(0.0, 0.0),
            confidence=hand.confidence,
            timestamp=timestamp,
            hands=hands_tuple,
        )


class GestureWorker:
    """Thread-safe MediaPipe Hand Landmarker + 8-command gesture pipeline."""

    def __init__(self, frame_queue: queue.Queue[FramePacket], cfg: dict[str, Any]) -> None:
        self.frame_queue = frame_queue
        self.cfg = cfg
        self.model_path = str(resolve_asset_path(cfg.get("hand_landmarker_model", "models/hand_landmarker.task")))
        self.classifier = GestureClassifier(GestureThresholds.from_dict(cfg))

        self._lock = threading.Lock()
        self._latest_event: GestureEvent | None = None
        self._latency_ms: float = 0.0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="gesture_worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.5)
            self._thread = None

    def latest_event(self) -> GestureEvent | None:
        with self._lock:
            return self._latest_event

    @property
    def latency_ms(self) -> float:
        with self._lock:
            return self._latency_ms

    def _run(self) -> None:
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=self.model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=int(self.cfg.get("num_hands", 2)),
            min_hand_detection_confidence=float(self.cfg.get("min_detection_confidence", 0.55)),
            min_hand_presence_confidence=float(self.cfg.get("min_presence_confidence", 0.55)),
            min_tracking_confidence=float(self.cfg.get("min_tracking_confidence", 0.55)),
        )
        last_ts = -1
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while not self._stop_event.is_set():
                try:
                    pkt = self.frame_queue.get(timeout=0.05)
                except queue.Empty:
                    continue

                t0 = time.perf_counter()
                ts_ms = max(last_ts + 1, pkt.timestamp_ms)
                last_ts = ts_ms
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=pkt.frame_rgb)
                res = landmarker.detect_for_video(mp_img, ts_ms)

                raw_hands: list[tuple[str, float, list[tuple[float, float, float]]]] = []
                for idx, lms in enumerate(res.hand_landmarks):
                    raw_label = "Unknown"
                    score = 0.0
                    if idx < len(res.handedness) and res.handedness[idx]:
                        raw_label = str(res.handedness[idx][0].category_name or "Unknown")
                        score = float(res.handedness[idx][0].score)
                    label = correct_handedness(raw_label, pkt.is_mirrored)
                    pts = [(float(p.x), float(p.y), float(p.z)) for p in lms]
                    raw_hands.append((label, score, pts))

                ev = self.classifier.process_raw_hands(raw_hands, pkt.timestamp)
                lat = (time.perf_counter() - t0) * 1000.0
                with self._lock:
                    self._latest_event = ev
                    self._latency_ms = lat
