"""Camera sensor thread using picamera2 (hardware) or synthetic frames (simulate)."""

import logging
import threading
import time
from typing import Any, Dict, Optional

import numpy as np

from .base import FrameData, SensorStatus
from .ring_buffer import RingBuffer

logger = logging.getLogger(__name__)


class CameraSensor:
    """Forward-facing Pi Camera Module acquisition thread."""

    def __init__(self, cfg: Dict[str, Any], simulate: bool = False) -> None:
        self.width = int(cfg.get("width", 640))
        self.height = int(cfg.get("height", 480))
        self.fps = float(cfg.get("fps", 15))
        self.buffer = RingBuffer[FrameData](int(cfg.get("buffer_size", 45)))
        self.simulate = simulate
        self.status = SensorStatus(name="camera")
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._picam2 = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="CameraThread", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._picam2 is not None:
            try:
                self._picam2.stop()
            except Exception:
                pass
        self.status.running = False

    def _init_hardware(self) -> None:
        from picamera2 import Picamera2  # type: ignore

        cam = Picamera2()
        config = cam.create_video_configuration(
            main={"size": (self.width, self.height), "format": "RGB888"}
        )
        cam.configure(config)
        cam.start()
        self._picam2 = cam

    def _generate_synthetic_frame(self, frame_id: int) -> np.ndarray:
        """Generate a synthetic road image with lane markings."""
        frame = np.full((self.height, self.width, 3), 70, dtype=np.uint8)
        # Road surface texture
        frame[int(self.height * 0.4) :, :] = 55
        # Horizon / sky
        frame[: int(self.height * 0.4), :] = (160, 140, 120)
        # Center dashed line
        if (frame_id // 5) % 2 == 0:
            cx = self.width // 2
            frame[int(self.height * 0.55) : int(self.height * 0.75), cx - 4 : cx + 4] = 220
        return frame

    def _run(self) -> None:
        self.status.running = True
        period = 1.0 / max(self.fps, 1.0)
        frame_id = 0

        if not self.simulate:
            try:
                self._init_hardware()
            except Exception as exc:
                self.status.healthy = False
                self.status.last_error = f"Camera init failed: {exc}"
                self.status.running = False
                logger.error(self.status.last_error)
                return

        while not self._stop_event.is_set():
            t0 = time.monotonic()
            try:
                if self.simulate:
                    frame = self._generate_synthetic_frame(frame_id)
                else:
                    frame = self._picam2.capture_array()
                ts = time.monotonic()
                self.buffer.append(FrameData(timestamp=ts, frame=frame, frame_id=frame_id))
                frame_id += 1
                self.status.healthy = True
                self.status.last_timestamp = ts
                self.status.sample_count += 1
            except Exception as exc:
                self.status.healthy = False
                self.status.last_error = f"Camera capture error: {exc}"
                logger.error(self.status.last_error)
                time.sleep(0.2)
                continue

            elapsed = time.monotonic() - t0
            sleep_time = period - elapsed
            if sleep_time > 0:
                self._stop_event.wait(sleep_time)

        self.status.running = False
