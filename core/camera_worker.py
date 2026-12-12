"""Capture & Sync Producer (camera_worker): shared webcam capture with monotonic timestamps."""

from __future__ import annotations

import logging
import queue
import threading
import time

import cv2

from .types import FramePacket

logger = logging.getLogger(__name__)


def _put_latest(q: queue.Queue[FramePacket], item: FramePacket) -> None:
    """Drop oldest frame if queue is full so workers always inspect the freshest frame."""
    while True:
        try:
            q.put_nowait(item)
            return
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                return


class CameraWorker:
    """Background webcam producer fanning out timestamped frames to gaze and gesture workers."""

    def __init__(
        self,
        device_id: int = 0,
        width: int = 1280,
        height: int = 720,
        target_fps: int = 30,
        mirror: bool = True,
        low_light_fps_boost: bool = True,
    ) -> None:
        self.device_id = device_id
        self.requested_width = width
        self.requested_height = height
        self.target_fps = target_fps
        self.mirror = mirror
        self.low_light_fps_boost = low_light_fps_boost

        self.gaze_queue: queue.Queue[FramePacket] = queue.Queue(maxsize=1)
        self.gesture_queue: queue.Queue[FramePacket] = queue.Queue(maxsize=1)

        self._lock = threading.Lock()
        self._latest_packet: FramePacket | None = None
        self._fps: float = 0.0
        self._actual_size: tuple[int, int] = (width, height)
        self._exposure_boosted = False

        self._cap: cv2.VideoCapture | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._start_err: Exception | None = None

    def start(self) -> tuple[int, int]:
        if self._thread is not None:
            return self._actual_size
        self._stop_event.clear()
        self._ready.clear()
        self._start_err = None
        self._thread = threading.Thread(target=self._run, name="camera_worker", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=8.0)
        if self._start_err is not None:
            raise self._start_err
        return self._actual_size

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.5)
            self._thread = None

    def latest_frame(self) -> FramePacket | None:
        with self._lock:
            return self._latest_packet

    @property
    def fps(self) -> float:
        with self._lock:
            return self._fps

    def _open_camera(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.device_id, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.device_id)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open webcam device_id={self.device_id}")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.requested_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.requested_height)
        cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if self.low_light_fps_boost:
            for _ in range(4):
                cap.read()
            t0 = time.perf_counter()
            n = 0
            while time.perf_counter() - t0 < 0.65 and n < 24:
                ok, _ = cap.read()
                if ok:
                    n += 1
            raw_fps = n / max(time.perf_counter() - t0, 1e-3)
            if raw_fps < 24.5:
                logger.info("Capture %.1f fps < 25 under auto-exposure; locking shutter for 30 fps.", raw_fps)
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
                cap.set(cv2.CAP_PROP_EXPOSURE, -5)
                self._exposure_boosted = True
                luma = []
                for _ in range(8):
                    ok, frm = cap.read()
                    if ok:
                        luma.append(float(frm.mean()))
                if luma and (sum(luma) / len(luma)) < 45.0:
                    cap.set(cv2.CAP_PROP_BRIGHTNESS, 190)
                    cap.set(cv2.CAP_PROP_GAMMA, 180)
        return cap

    def _run(self) -> None:
        try:
            self._cap = self._open_camera()
            w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self._actual_size = (w, h)
        except Exception as exc:
            self._start_err = exc
            self._ready.set()
            return

        self._ready.set()
        t_start = time.perf_counter()
        last_ts_ms = -1
        frame_idx = 0
        fps_t0 = t_start
        fps_count = 0

        try:
            while not self._stop_event.is_set():
                ok, frame_bgr = self._cap.read()
                if not ok or frame_bgr is None:
                    time.sleep(0.002)
                    continue

                if self.mirror:
                    frame_bgr = cv2.flip(frame_bgr, 1)
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                now = time.perf_counter()
                ts_ms = max(last_ts_ms + 1, int((now - t_start) * 1000))
                last_ts_ms = ts_ms
                frame_idx += 1

                fh, fw = frame_bgr.shape[:2]
                pkt = FramePacket(
                    frame_bgr=frame_bgr,
                    frame_rgb=frame_rgb,
                    timestamp=now,
                    timestamp_ms=ts_ms,
                    width=fw,
                    height=fh,
                    frame_index=frame_idx,
                    is_mirrored=self.mirror,
                )

                fps_count += 1
                if fps_count >= 15:
                    dt = max(now - fps_t0, 1e-4)
                    inst_fps = fps_count / dt
                    fps_t0 = now
                    fps_count = 0
                else:
                    inst_fps = None

                with self._lock:
                    self._latest_packet = pkt
                    if inst_fps is not None:
                        self._fps = inst_fps

                _put_latest(self.gaze_queue, pkt)
                _put_latest(self.gesture_queue, pkt)
        finally:
            if self._cap is not None:
                if self._exposure_boosted:
                    try:
                        self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
                        self._cap.set(cv2.CAP_PROP_BRIGHTNESS, 0)
                        self._cap.set(cv2.CAP_PROP_GAMMA, 120)
                    except Exception:
                        pass
                self._cap.release()
                self._cap = None
