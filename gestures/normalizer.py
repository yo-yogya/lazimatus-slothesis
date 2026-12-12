"""Scale- and translation-invariant 3D hand landmark normalization & trajectory buffer (Section 4)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from core.types import NormalizedHand

# MediaPipe 21-landmark indices
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

FINGER_LANDMARKS = {
    "index": (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
}


@dataclass(frozen=True, slots=True)
class TrajectorySample:
    """One entry in the N=20 sliding trajectory buffer."""

    timestamp: float
    wrist_xy: tuple[float, float]
    palm_scale: float
    roll_deg: float
    vx_norm: float
    vy_norm: float
    d_roll_deg: float


def _joint_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at vertex b formed by segments b->a and b->c in degrees [0..180]."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cos_t = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cos_t))


def _unwrap_delta_deg(prev_deg: float, curr_deg: float) -> float:
    """Signed shortest angular delta in [-180, +180]."""
    d = (curr_deg - prev_deg + 180.0) % 360.0 - 180.0
    return d


class HandNormalizer:
    """Normalizes raw 21x3 landmarks and maintains per-hand 20-frame trajectory ring buffers."""

    def __init__(self, buffer_size: int = 20, eps: float = 1e-6) -> None:
        self.buffer_size = max(5, int(buffer_size))
        self.eps = eps
        self._history: dict[str, deque[TrajectorySample]] = {}

    def get_history(self, handedness: str) -> deque[TrajectorySample]:
        return self._history.setdefault(handedness, deque(maxlen=self.buffer_size))

    def clear_hand(self, handedness: str) -> None:
        self._history.pop(handedness, None)

    def normalize(
        self,
        raw_landmarks: Sequence[tuple[float, float, float]] | np.ndarray,
        handedness: str,
        confidence: float,
        timestamp: float,
    ) -> NormalizedHand:
        pts = np.asarray(raw_landmarks, dtype=np.float64).reshape(21, 3)

        # 1. Origin shift: P'_i = P_i - P_0
        p0 = pts[WRIST]
        shifted = pts - p0

        # 2. Palm scale normalization: S = ||P_9 - P_0||_2 + eps
        palm_scale = float(np.linalg.norm(shifted[MIDDLE_MCP])) + self.eps
        norm = shifted / palm_scale

        # 3a. 3D Pinch distances: ||P_hat_thumb_tip - P_hat_finger_tip||_2
        thumb_tip = norm[THUMB_TIP]
        pinch_distances = {
            name: float(np.linalg.norm(thumb_tip - norm[tip_idx]))
            for name, (_, _, _, tip_idx) in FINGER_LANDMARKS.items()
        }

        # 3b. 3D Curl / extension ratios (tip-to-wrist vs pip-to-wrist + PIP joint angle)
        curl_ratios: dict[str, float] = {}
        extended: dict[str, bool] = {}
        curled: dict[str, bool] = {}
        for name, (mcp_i, pip_i, dip_i, tip_i) in FINGER_LANDMARKS.items():
            d_tip = float(np.linalg.norm(norm[tip_i]))
            d_pip = float(np.linalg.norm(norm[pip_i])) + 1e-6
            ratio = d_tip / d_pip
            pip_angle = _joint_angle_deg(norm[mcp_i], norm[pip_i], norm[dip_i])
            curl_ratios[name] = ratio
            extended[name] = (ratio > 1.12) and (pip_angle > 130.0) and (d_tip > 1.35)
            curled[name] = (ratio < 1.05) or (pip_angle < 115.0) or (d_tip < 1.18)

        # Thumb extension check (3D distance from thumb tip to index MCP & pinky MCP)
        thumb_ext = (
            float(np.linalg.norm(norm[THUMB_TIP] - norm[INDEX_MCP])) > 0.40
            and float(np.linalg.norm(norm[THUMB_TIP] - norm[PINKY_MCP])) > 0.70
        )
        extended["thumb"] = thumb_ext

        # 3c. Hand orientation / roll: angle of vector index_MCP(5) -> pinky_MCP(17) in image plane
        v_knuckle = norm[PINKY_MCP][:2] - norm[INDEX_MCP][:2]
        roll_deg = math.degrees(math.atan2(float(v_knuckle[1]), float(v_knuckle[0])))

        # 3d. Dynamic trajectory buffer: normalized wrist velocity & roll delta
        wrist_xy = (float(p0[0]), float(p0[1]))
        hist = self.get_history(handedness)
        vx_norm = 0.0
        vy_norm = 0.0
        d_roll = 0.0
        if hist:
            prev = hist[-1]
            dt = max(1e-3, timestamp - prev.timestamp)
            if dt < 0.35:
                vx_norm = ((wrist_xy[0] - prev.wrist_xy[0]) / palm_scale) / dt
                vy_norm = ((wrist_xy[1] - prev.wrist_xy[1]) / palm_scale) / dt
                d_roll = _unwrap_delta_deg(prev.roll_deg, roll_deg)
            else:
                hist.clear()

        hist.append(
            TrajectorySample(
                timestamp=timestamp,
                wrist_xy=wrist_xy,
                palm_scale=palm_scale,
                roll_deg=roll_deg,
                vx_norm=vx_norm,
                vy_norm=vy_norm,
                d_roll_deg=d_roll,
            )
        )

        return NormalizedHand(
            handedness=handedness,
            confidence=confidence,
            palm_scale=palm_scale,
            wrist_xy=wrist_xy,
            landmarks_norm=norm,
            pinch_distances=pinch_distances,
            curl_ratios=curl_ratios,
            extended=extended,
            curled=curled,
            roll_deg=roll_deg,
            wrist_velocity=(vx_norm, vy_norm),
            roll_delta_deg=d_roll,
        )
