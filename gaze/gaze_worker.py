"""EyeTrax gaze pipeline & asynchronous gaze_worker (Sections 2 & 3, Milestone 2)."""

from __future__ import annotations

from collections import deque
import logging
from pathlib import Path
import queue
import threading
import time
from typing import Any

import cv2
from eyetrax import GazeEstimator, make_kalman
from eyetrax.calibration.common import _pulse_and_capture, compute_grid_points, wait_for_face_and_countdown
from eyetrax.filters import KalmanEMASmoother, KalmanSmoother, KDESmoother, NoSmoother
from eyetrax.utils.screen import get_screen_size
import numpy as np

from core.config_loader import resolve_asset_path, resolve_writable_path
from core.types import FramePacket, GazeSample
from gaze.stabilizer import GazeStabilizer, StabilizerConfig

logger = logging.getLogger(__name__)


def build_smoother(name: str, screen_w: int, screen_h: int, ema_alpha: float = 0.25):
    """Instantiate configured EyeTrax filter (kalman | kalman_ema | kde | noop)."""
    key = name.strip().lower()
    if key == "kalman":
        return KalmanSmoother(make_kalman())
    if key == "kalman_ema":
        return KalmanEMASmoother(make_kalman(), ema_alpha=float(ema_alpha))
    if key == "kde":
        return KDESmoother(screen_w, screen_h)
    return NoSmoother()


class _FrameQueueCapAdapter:
    """Adapter presenting CameraWorker's gaze_queue as a cv2.VideoCapture-like .read() source."""

    def __init__(self, frame_queue: queue.Queue[FramePacket]) -> None:
        self._q = frame_queue

    def read(self) -> tuple[bool, np.ndarray | None]:
        try:
            pkt = self._q.get(timeout=0.1)
        except queue.Empty:
            return False, None
        img = cv2.flip(pkt.frame_bgr, 1) if pkt.is_mirrored else pkt.frame_bgr
        return True, img


def run_eyetrax_calibration(
    estimator: GazeEstimator,
    method: str = "9p",
    frame_queue: queue.Queue[FramePacket] | None = None,
    camera_index: int = 0,
    calib_save_path: Path | None = None,
) -> bool:
    """Run EyeTrax calibration (9p | 5p | lissajous) and optionally save model."""
    sw, sh = get_screen_size()
    m = method.strip().lower()

    if frame_queue is None:
        from eyetrax import run_5_point_calibration, run_9_point_calibration, run_lissajous_calibration

        if m == "5p":
            run_5_point_calibration(estimator, camera_index=camera_index)
        elif m == "lissajous":
            run_lissajous_calibration(estimator, camera_index=camera_index)
        else:
            run_9_point_calibration(estimator, camera_index=camera_index)
        trained = hasattr(estimator.model.scaler, "mean_")
    else:
        cap_adapter = _FrameQueueCapAdapter(frame_queue)
        if not wait_for_face_and_countdown(cap_adapter, estimator, sw, sh, 2):
            cv2.destroyAllWindows()
            return False

        if m == "lissajous":
            A, B, a, b, d = sw * 0.4, sh * 0.4, 3, 2, 0
            total_time = 5.0
            fps = 30
            frames = int(total_time * fps)
            acc_steps = [0.3 + 0.7 * np.sin(np.pi * (i / max(1, frames - 1))) for i in range(frames)]
            total_acc = max(sum(acc_steps) / fps, 1e-6)
            feats, targs = [], []
            acc = 0.0
            for spd in acc_steps:
                acc += spd / fps
                t = (acc / total_acc) * (2.0 * np.pi)
                ok, frm = cap_adapter.read()
                if not ok or frm is None:
                    continue
                x = A * np.sin(a * t + d) + sw / 2.0
                y = B * np.sin(b * t) + sh / 2.0
                canvas = np.zeros((sh, sw, 3), dtype=np.uint8)
                cv2.circle(canvas, (int(x), int(y)), 20, (0, 255, 0), -1)
                cv2.imshow("Calibration", canvas)
                if cv2.waitKey(1) == 27:
                    cv2.destroyAllWindows()
                    return False
                ft, blink = estimator.extract_features(frm)
                if ft is not None and not blink:
                    feats.append(ft)
                    targs.append([x, y])
        else:
            order = (
                [(1, 1), (0, 0), (2, 0), (0, 2), (2, 2)]
                if m == "5p"
                else [(1, 1), (0, 0), (2, 0), (0, 2), (2, 2), (1, 0), (0, 1), (2, 1), (1, 2)]
            )
            pts = compute_grid_points(order, sw, sh)
            res = _pulse_and_capture(estimator, cap_adapter, pts, sw, sh)
            if res is None:
                cv2.destroyAllWindows()
                return False
            feats, targs = res

        cv2.destroyAllWindows()
        if not feats:
            return False
        estimator.train(np.array(feats), np.array(targs))
        trained = hasattr(estimator.model.scaler, "mean_")

    if trained and calib_save_path is not None:
        calib_save_path.parent.mkdir(parents=True, exist_ok=True)
        estimator.save_model(calib_save_path)
        logger.info("Saved EyeTrax calibration model to %s", calib_save_path)
    return trained


class GazeWorker:
    """Asynchronous EyeTrax gaze estimation worker publishing timestamped GazeSample history."""

    def __init__(self, frame_queue: queue.Queue[FramePacket], cfg: dict[str, Any]) -> None:
        self.frame_queue = frame_queue
        self.cfg = cfg
        self.screen_w, self.screen_h = get_screen_size()

        face_model = resolve_asset_path(cfg.get("face_landmarker_model", "models/face_landmarker.task"))
        self.calib_path = resolve_writable_path(cfg.get("calibration_file", "models/eyetrax_calibration.pkl"))

        self.estimator = GazeEstimator(
            model_name=str(cfg.get("model_name", "ridge")),
            face_landmarker_model=str(face_model),
        )
        if self.calib_path.exists():
            try:
                self.estimator.load_model(self.calib_path)
                logger.info("Loaded EyeTrax calibration from %s", self.calib_path)
            except Exception as exc:
                logger.warning("Failed to load EyeTrax calibration (%s); using uncalibrated mode.", exc)

        self.smoother = build_smoother(
            name=str(cfg.get("smoother", "kalman")),
            screen_w=self.screen_w,
            screen_h=self.screen_h,
            ema_alpha=float(cfg.get("ema_alpha", 0.25)),
        )
        self.stabilizer = GazeStabilizer(
            screen_w=self.screen_w,
            screen_h=self.screen_h,
            cfg=StabilizerConfig.from_dict(cfg),
        )

        self._lock = threading.Lock()
        self._history: deque[GazeSample] = deque(maxlen=60)
        self._last_valid_xy: tuple[float, float] = (self.screen_w * 0.5, self.screen_h * 0.5)
        self._latency_ms: float = 0.0
        self._calibrating = threading.Event()
        self._calib_request = threading.Event()

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def is_calibrated(self) -> bool:
        return hasattr(self.estimator.model.scaler, "mean_")

    @property
    def latency_ms(self) -> float:
        with self._lock:
            return self._latency_ms

    def request_recalibration(self) -> None:
        self._calib_request.set()

    def calibrate_blocking(self, method: str | None = None) -> bool:
        """Run interactive EyeTrax calibration cleanly using this worker's frame queue."""
        self._calibrating.set()
        try:
            m = method or str(self.cfg.get("calibration_method", "9p"))
            ok = run_eyetrax_calibration(
                estimator=self.estimator,
                method=m,
                frame_queue=self.frame_queue,
                calib_save_path=self.calib_path,
            )
            self.smoother = build_smoother(
                name=str(self.cfg.get("smoother", "kalman")),
                screen_w=self.screen_w,
                screen_h=self.screen_h,
                ema_alpha=float(self.cfg.get("ema_alpha", 0.25)),
            )
            self.stabilizer.reset()
            return ok
        finally:
            self._calib_request.clear()
            self._calibrating.clear()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="gaze_worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.5)
            self._thread = None
        self.estimator.close()

    def latest_sample(self) -> GazeSample | None:
        with self._lock:
            return self._history[-1] if self._history else None

    def nearest_sample(self, target_timestamp: float, max_delta_sec: float = 0.200) -> GazeSample | None:
        """Return gaze sample closest to target_timestamp within <= max_delta_sec."""
        with self._lock:
            best: GazeSample | None = None
            best_dt = max_delta_sec
            for sample in reversed(self._history):
                dt = abs(sample.timestamp - target_timestamp)
                if dt <= best_dt:
                    best_dt = dt
                    best = sample
            return best

    def _run(self) -> None:
        while not self._stop_event.is_set():
            if self._calib_request.is_set():
                self.calibrate_blocking()
                continue
            if self._calibrating.is_set():
                time.sleep(0.02)
                continue

            try:
                pkt = self.frame_queue.get(timeout=0.05)
            except queue.Empty:
                continue

            t0 = time.perf_counter()
            # Keep orientation identical to EyeTrax calibration (un-flipped camera coordinates)
            raw_bgr = cv2.flip(pkt.frame_bgr, 1) if pkt.is_mirrored else pkt.frame_bgr
            features, blink = self.estimator.extract_features(raw_bgr)
            lat = (time.perf_counter() - t0) * 1000.0

            if features is None:
                sample = GazeSample(
                    gaze_x=self._last_valid_xy[0],
                    gaze_y=self._last_valid_xy[1],
                    raw_x=self._last_valid_xy[0],
                    raw_y=self._last_valid_xy[1],
                    confidence=0.0,
                    timestamp=pkt.timestamp,
                    is_blinking=False,
                    calibrated=self.is_calibrated,
                )
            elif blink:
                if self.is_calibrated:
                    sample = self.stabilizer.update(
                        self._last_valid_xy[0],
                        self._last_valid_xy[1],
                        0.2,
                        pkt.timestamp,
                        is_blinking=True,
                    )
                    sample = GazeSample(
                        gaze_x=sample.gaze_x,
                        gaze_y=sample.gaze_y,
                        raw_x=sample.raw_x,
                        raw_y=sample.raw_y,
                        confidence=sample.confidence,
                        timestamp=sample.timestamp,
                        is_blinking=True,
                        calibrated=True,
                    )
                else:
                    sample = GazeSample(
                        gaze_x=self._last_valid_xy[0],
                        gaze_y=self._last_valid_xy[1],
                        raw_x=self._last_valid_xy[0],
                        raw_y=self._last_valid_xy[1],
                        confidence=0.2,
                        timestamp=pkt.timestamp,
                        is_blinking=True,
                        calibrated=False,
                    )
            else:
                if self.is_calibrated:
                    pred = self.estimator.predict(np.array([features]))[0]
                    rx = float(np.clip(pred[0], 0, self.screen_w - 1))
                    ry = float(np.clip(pred[1], 0, self.screen_h - 1))
                    if self.stabilizer.cfg.mode.strip().lower() == "none":
                        sx, sy = self.smoother.step(int(round(rx)), int(round(ry)))
                        sx = float(np.clip(sx, 0, self.screen_w - 1))
                        sy = float(np.clip(sy, 0, self.screen_h - 1))
                        sample = GazeSample(sx, sy, rx, ry, 1.0, pkt.timestamp, False, True)
                    else:
                        sample = self.stabilizer.update(rx, ry, 1.0, pkt.timestamp, is_blinking=False)
                    self._last_valid_xy = (sample.gaze_x, sample.gaze_y)
                else:
                    # Fallback center preview before user runs calibration
                    rx = self.screen_w * 0.5
                    ry = self.screen_h * 0.5
                    self._last_valid_xy = (rx, ry)
                    sample = GazeSample(
                        gaze_x=rx,
                        gaze_y=ry,
                        raw_x=rx,
                        raw_y=ry,
                        confidence=0.25,
                        timestamp=pkt.timestamp,
                        is_blinking=False,
                        calibrated=False,
                    )

            with self._lock:
                self._history.append(sample)
                self._latency_ms = lat
