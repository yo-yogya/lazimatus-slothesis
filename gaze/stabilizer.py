"""Gaze stabilization filters: 100ms lookahead circular-shake averager & One Euro filter."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from core.types import GazeSample


@dataclass(frozen=True, slots=True)
class StabilizerConfig:
    """Configuration for gaze stabilization & anti-shake filtering."""

    mode: str = "one_euro"             # one_euro | none | fixation_cluster (zero intentional delay)
    buffer_delay_ms: float = 0.0       # 0 ms default: zero intentional gaze buffering latency
    window_sec: float = 1.0            # Rolling window when fixation_cluster is explicitly chosen
    shake_radius_px: float = 120.0     # Radius within which movement is treated as circular/fixation jitter
    saccade_exit_px: float = 165.0     # Distance to break out of fixation cluster
    saccade_confirm_frames: int = 3    # Consecutive frames needed to confirm new saccade
    deadband_px: float = 16.0          # Micro-jitter deadband in fixation_cluster mode
    smooth_alpha: float = 0.25         # Smooth glide toward trimmed mean outside deadband
    trim_fraction: float = 0.15        # Reject top 15% outlier spikes in 1s window
    pre_blink_discard_ms: float = 0.0
    post_blink_hold_ms: float = 0.0
    one_euro_min_cutoff: float = 0.25
    one_euro_beta: float = 0.003
    drift_deadband_px: float = 28.0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StabilizerConfig":
        return cls(
            mode=str(d.get("stabilizer", "one_euro")),
            buffer_delay_ms=float(d.get("buffer_delay_ms", 0.0)),
            window_sec=float(d.get("stabilizer_window_sec", 1.0)),
            shake_radius_px=float(d.get("shake_radius_px", 120.0)),
            saccade_exit_px=float(d.get("saccade_exit_px", 165.0)),
            saccade_confirm_frames=int(d.get("saccade_confirm_frames", 3)),
            deadband_px=float(d.get("deadband_px", 16.0)),
            smooth_alpha=float(d.get("stabilizer_smooth_alpha", 0.25)),
            trim_fraction=float(d.get("trim_fraction", 0.15)),
            pre_blink_discard_ms=float(d.get("pre_blink_discard_ms", 0.0)),
            post_blink_hold_ms=float(d.get("post_blink_hold_ms", 0.0)),
            one_euro_min_cutoff=float(d.get("one_euro_min_cutoff", 0.25)),
            one_euro_beta=float(d.get("one_euro_beta", 0.003)),
            drift_deadband_px=float(d.get("drift_deadband_px", 28.0)),
        )


@dataclass(slots=True)
class _SampleNode:
    x: float
    y: float
    t: float
    conf: float


class _OneEuro1D:
    def __init__(self, min_cutoff: float = 0.45, beta: float = 0.0012, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x: float | None = None
        self._dx: float = 0.0
        self._t: float | None = None

    @staticmethod
    def _alpha(dt: float, cutoff: float) -> float:
        tau = 1.0 / max(2.0 * math.pi * cutoff, 1e-6)
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def reset(self) -> None:
        self._x = None
        self._dx = 0.0
        self._t = None

    def step(self, x: float, t: float) -> float:
        if self._x is None or self._t is None:
            self._x = x
            self._t = t
            self._dx = 0.0
            return x
        dt = max(1e-4, t - self._t)
        self._t = t
        dx = (x - self._x) / dt
        ad = self._alpha(dt, self.d_cutoff)
        self._dx = ad * dx + (1.0 - ad) * self._dx
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        a = self._alpha(dt, cutoff)
        self._x = a * x + (1.0 - a) * self._x
        return self._x


class GazeStabilizer:
    """Stabilizes EyeTrax gaze coordinates against circular/fixation shakiness."""

    def __init__(self, screen_w: int, screen_h: int, cfg: StabilizerConfig | None = None) -> None:
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.cfg = cfg or StabilizerConfig()

        self._raw_buf: deque[_SampleNode] = deque()
        self._blink_hold_until: float = -1e9
        self._stable_xy: tuple[float, float] = (screen_w * 0.5, screen_h * 0.5)
        self._has_init = False
        self.is_shaking_locked = False
        self.window_rms_px = 0.0

        self._oe_x = _OneEuro1D(self.cfg.one_euro_min_cutoff, self.cfg.one_euro_beta)
        self._oe_y = _OneEuro1D(self.cfg.one_euro_min_cutoff, self.cfg.one_euro_beta)

    def reset(self) -> None:
        self._raw_buf.clear()
        self._blink_hold_until = -1e9
        self._has_init = False
        self.is_shaking_locked = False
        self.window_rms_px = 0.0
        self._oe_x.reset()
        self._oe_y.reset()

    def _clamp(self, x: float, y: float) -> tuple[float, float]:
        return (
            max(0.0, min(float(self.screen_w - 1), float(x))),
            max(0.0, min(float(self.screen_h - 1), float(y))),
        )

    def update(self, raw_x: float, raw_y: float, conf: float, t: float, is_blinking: bool) -> GazeSample:
        """Ingest raw gaze measurement and return stabilized GazeSample."""
        # Retroactive pre-blink rejection + post-blink freeze
        if is_blinking:
            self._blink_hold_until = max(self._blink_hold_until, t + self.cfg.post_blink_hold_ms / 1000.0)
            pre_cutoff = t - self.cfg.pre_blink_discard_ms / 1000.0
            while self._raw_buf and self._raw_buf[-1].t >= pre_cutoff:
                self._raw_buf.pop()

        if is_blinking or t < self._blink_hold_until or conf <= 0.0:
            return GazeSample(
                gaze_x=self._stable_xy[0],
                gaze_y=self._stable_xy[1],
                raw_x=raw_x,
                raw_y=raw_y,
                confidence=0.2 if is_blinking else 0.0,
                timestamp=t,
                is_blinking=is_blinking,
                calibrated=True,
            )

        rx, ry = self._clamp(raw_x, raw_y)
        mode = self.cfg.mode.strip().lower()

        if mode == "none":
            self._stable_xy = (rx, ry)
            self._has_init = True
            return GazeSample(rx, ry, rx, ry, conf, t, False, True)

        if mode == "one_euro":
            sx = self._oe_x.step(rx, t)
            sy = self._oe_y.step(ry, t)
            sx, sy = self._clamp(sx, sy)
            if self._has_init and self.cfg.drift_deadband_px > 0.0:
                px, py = self._stable_xy
                dx, dy = sx - px, sy - py
                dist = math.hypot(dx, dy)
                if dist <= self.cfg.drift_deadband_px:
                    sx, sy = px, py
                elif dist > 1e-6:
                    # Soft-knee continuous pull outside deadband prevents jump + calms drift
                    step = dist - self.cfg.drift_deadband_px
                    sx = px + (dx / dist) * step
                    sy = py + (dy / dist) * step
            sx, sy = self._clamp(sx, sy)
            self._stable_xy = (sx, sy)
            self._has_init = True
            return GazeSample(sx, sy, rx, ry, conf, t, False, True)

        # Default: fixation_cluster (deliberate lookahead delay + circular shake detection + 1s trimmed avg)
        self._raw_buf.append(_SampleNode(rx, ry, t, conf))
        max_keep = max(self.cfg.window_sec + self.cfg.buffer_delay_ms / 1000.0 + 0.5, 2.0)
        while self._raw_buf and (t - self._raw_buf[0].t) > max_keep:
            self._raw_buf.popleft()

        if not self._has_init:
            self._stable_xy = (rx, ry)
            self._has_init = True
            return GazeSample(rx, ry, rx, ry, conf, t, False, True)

        # Split buffer into window up to eval_t, and newer lookahead tail (eval_t..t]
        delay_sec = max(0.0, self.cfg.buffer_delay_ms) / 1000.0
        eval_t = t - delay_sec
        win_start = eval_t - self.cfg.window_sec

        win_pts = [p for p in self._raw_buf if win_start <= p.t <= eval_t]
        lookahead = [p for p in self._raw_buf if p.t > eval_t] if delay_sec > 0.0 else list(self._raw_buf)

        # If buffer hasn't accumulated past delay_sec yet, use available samples
        if not win_pts:
            win_pts = list(self._raw_buf)

        # 1. Check lookahead frames for genuine saccade breakout from current stable point
        n_conf = max(2, self.cfg.saccade_confirm_frames)
        if len(lookahead) >= n_conf:
            tail = lookahead[-n_conf:]
            all_far = all(
                math.hypot(p.x - self._stable_xy[0], p.y - self._stable_xy[1]) >= self.cfg.saccade_exit_px
                for p in tail
            )
            if all_far:
                # Confirm the new samples form a coherent new target rather than wild jumps
                tx_mean = sum(p.x for p in tail) / len(tail)
                ty_mean = sum(p.y for p in tail) / len(tail)
                spread = max(math.hypot(p.x - tx_mean, p.y - ty_mean) for p in tail)
                if spread <= self.cfg.shake_radius_px * 1.1:
                    # Drop old pre-saccade history and transition cleanly to new target
                    saccade_t0 = tail[0].t
                    while self._raw_buf and self._raw_buf[0].t < saccade_t0:
                        self._raw_buf.popleft()
                    self._stable_xy = self._clamp(tx_mean, ty_mean)
                    self.is_shaking_locked = False
                    return GazeSample(
                        gaze_x=self._stable_xy[0],
                        gaze_y=self._stable_xy[1],
                        raw_x=rx,
                        raw_y=ry,
                        confidence=conf,
                        timestamp=t,
                        is_blinking=False,
                        calibrated=True,
                    )

        # 2. Compute 1-second window centroid & circular-shake diagnostics
        xs = np.array([p.x for p in win_pts], dtype=np.float64)
        ys = np.array([p.y for p in win_pts], dtype=np.float64)
        med_x = float(np.median(xs))
        med_y = float(np.median(ys))
        dists = np.hypot(xs - med_x, ys - med_y)

        # Trimmed 1s mean: keep closest (1 - trim_fraction) points to median
        k_keep = max(1, int(round(len(win_pts) * (1.0 - self.cfg.trim_fraction))))
        keep_idx = np.argsort(dists)[:k_keep]
        avg_x = float(np.mean(xs[keep_idx]))
        avg_y = float(np.mean(ys[keep_idx]))

        rms_rad = float(np.sqrt(np.mean((xs[keep_idx] - avg_x) ** 2 + (ys[keep_idx] - avg_y) ** 2)))
        self.window_rms_px = rms_rad

        net_disp = math.hypot(win_pts[-1].x - win_pts[0].x, win_pts[-1].y - win_pts[0].y) if len(win_pts) >= 2 else 0.0
        path_len = (
            sum(math.hypot(win_pts[i].x - win_pts[i - 1].x, win_pts[i].y - win_pts[i - 1].y) for i in range(1, len(win_pts)))
            if len(win_pts) >= 2
            else 0.0
        )

        # Circular / oscillatory shake around a centroid: small RMS radius OR high tortuosity (circling)
        is_circular_shake = (rms_rad <= self.cfg.shake_radius_px) or (
            path_len > 2.5 * max(net_disp, 1.0) and rms_rad <= self.cfg.shake_radius_px * 1.4
        )
        self.is_shaking_locked = is_circular_shake

        if is_circular_shake:
            # Stay stable on the 1-second trimmed average; absorb micro changes inside deadband
            err_from_cur = math.hypot(avg_x - self._stable_xy[0], avg_y - self._stable_xy[1])
            if err_from_cur <= self.cfg.deadband_px:
                out_x, out_y = self._stable_xy
            else:
                a = self.cfg.smooth_alpha
                out_x = (1.0 - a) * self._stable_xy[0] + a * avg_x
                out_y = (1.0 - a) * self._stable_xy[1] + a * avg_y
        else:
            # Smoothly follow intentional continuous gaze drift
            a = min(0.65, max(0.35, self.cfg.smooth_alpha * 1.8))
            out_x = (1.0 - a) * self._stable_xy[0] + a * avg_x
            out_y = (1.0 - a) * self._stable_xy[1] + a * avg_y

        self._stable_xy = self._clamp(out_x, out_y)
        return GazeSample(
            gaze_x=self._stable_xy[0],
            gaze_y=self._stable_xy[1],
            raw_x=rx,
            raw_y=ry,
            confidence=conf,
            timestamp=t,
            is_blinking=False,
            calibrated=True,
        )
