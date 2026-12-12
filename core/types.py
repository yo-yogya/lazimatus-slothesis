"""Shared timestamped data types for capture, gaze, gesture, fusion, and actions."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


@dataclass(slots=True)
class FramePacket:
    """Timestamped webcam frame shared across gaze and hand workers."""

    frame_bgr: np.ndarray
    frame_rgb: np.ndarray
    timestamp: float          # monotonic time.perf_counter() seconds
    timestamp_ms: int         # strictly monotonic milliseconds for MediaPipe VIDEO mode
    width: int
    height: int
    frame_index: int
    is_mirrored: bool = True


@dataclass(frozen=True, slots=True)
class GazeSample:
    """Output emitted by gaze_worker."""

    gaze_x: float
    gaze_y: float
    raw_x: float
    raw_y: float
    confidence: float
    timestamp: float
    is_blinking: bool = False
    calibrated: bool = False


class GestureID(str, Enum):
    """8-command baseline vocabulary + dynamic directions."""

    NONE = "NONE"
    PALM_HOLD = "G01_PALM_HOLD"
    INDEX_PINCH_TAP = "G02_INDEX_PINCH_TAP"
    INDEX_PINCH_DRAG = "G03_INDEX_PINCH_DRAG"
    MIDDLE_PINCH_TAP = "G04_MIDDLE_PINCH_TAP"
    TWO_FINGER_SWIPE = "G05_TWO_FINGER_SWIPE"
    TWO_HAND_SPREAD = "G06_TWO_HAND_SPREAD"
    PINCH_WRIST_ROLL = "G07_PINCH_WRIST_ROLL"
    FIST_HOLD = "G08_FIST_HOLD"


class GestureState(str, Enum):
    """Lifecycle phase of a gesture event."""

    NONE = "NONE"
    ONSET = "ONSET"          # Gesture began (used to lock gaze target)
    ACTIVE = "ACTIVE"        # Ongoing continuous hold/motion
    TRIGGER = "TRIGGER"      # Completed discrete command
    RELEASE = "RELEASE"      # Continuous hold ended cleanly
    CANCEL = "CANCEL"        # Dropped/aborted safely


@dataclass(frozen=True, slots=True)
class NormalizedHand:
    """Scale- and translation-invariant 3D hand features (Section 4)."""

    handedness: str
    confidence: float
    palm_scale: float
    wrist_xy: tuple[float, float]
    landmarks_norm: np.ndarray          # (21, 3) normalized: (P_i - P_0) / S
    pinch_distances: dict[str, float]   # index, middle, ring, pinky
    curl_ratios: dict[str, float]       # tip-to-wrist / pip-to-wrist
    extended: dict[str, bool]           # thumb, index, middle, ring, pinky
    curled: dict[str, bool]             # index, middle, ring, pinky
    roll_deg: float                     # image-plane angle index_MCP(5) -> pinky_MCP(17)
    wrist_velocity: tuple[float, float] # palm-normalized velocity (dx_hat/dt, dy_hat/dt)
    roll_delta_deg: float


@dataclass(frozen=True, slots=True)
class GestureEvent:
    """Output emitted by gesture_worker."""

    name: GestureID
    hand: str                 # Left | Right | Bimanual | None
    state: GestureState
    analog_value: float       # e.g. delta D, delta theta, swipe speed
    direction: str            # UP | DOWN | LEFT | RIGHT | ""
    delta_xy: tuple[float, float]
    confidence: float
    timestamp: float
    hands: tuple[NormalizedHand, ...] = ()


class FSMState(str, Enum):
    """Explicit Multimodal Fusion FSM states (Section 6)."""

    PAUSED = "PAUSED"
    IDLE_ARMED = "IDLE_ARMED"
    TARGET_LOCKED = "TARGET_LOCKED"
    ACTIVE_CONTINUOUS = "ACTIVE_CONTINUOUS"
    COOLDOWN = "COOLDOWN"


@dataclass(frozen=True, slots=True)
class ActionCommand:
    """Command dispatched to decoupled Command Executor."""

    gesture_id: GestureID
    action_name: str
    x_px: int
    y_px: int
    analog_value: float = 0.0
    direction: str = ""
    delta_xy: tuple[float, float] = (0.0, 0.0)
    is_continuous_start: bool = False
    is_continuous_update: bool = False
    is_continuous_end: bool = False
    is_cancel: bool = False
    timestamp: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class FusionSnapshot:
    """Full multimodal pipeline state for telemetry & Debug HUD."""

    fsm_state: FSMState
    gaze: GazeSample | None
    gesture: GestureEvent | None
    locked_xy: tuple[int, int] | None
    pointer_xy: tuple[int, int]
    command: ActionCommand | None
    sync_delta_ms: float
    reason: str = ""
    spot_locked: bool = False
    hold_remaining_sec: float = 0.0
