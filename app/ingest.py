"""Frame ingestion: RTSP stream, local image/video file, or synthetic demo source.

All modes publish the freshest frame into shared state; the detection loop
always works on the newest frame and skips stale ones. RTSP reconnects with
bounded backoff. Stream URLs are never logged with credentials.
"""
import os
import threading
import time

import cv2
import numpy as np

from .config import Settings

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
VIDEO_EXTS = (".mp4", ".avi", ".mkv", ".mov")


class FrameSource(threading.Thread):
    def __init__(self, settings: Settings):
        super().__init__(daemon=True, name="frame-source")
        self.s = settings
        self.lock = threading.Lock()
        self.capture_fps = 0.0
        self._frame = None
        self._seq = 0
        self._last_pub = 0.0
        self._stop = threading.Event()

    def latest(self):
        with self.lock:
            return (None, self._seq) if self._frame is None else (self._frame.copy(), self._seq)

    def stop(self):
        self._stop.set()

    def _label(self) -> str:
        return "rtsp://<redacted>" if self.s.source.startswith("rtsp") else self.s.source

    def _log(self, msg: str):
        print(f"[source {self._label()}] {msg}", flush=True)

    def _publish(self, frame: np.ndarray, period: float):
        now = time.time()
        if self._last_pub:
            fps = 1.0 / max(now - self._last_pub, 1e-6)
            self.capture_fps = fps if self.capture_fps == 0 else 0.9 * self.capture_fps + 0.1 * fps
        self._last_pub = now
        with self.lock:
            self._frame = frame
            self._seq += 1
        if period > 0:
            time.sleep(period)

    def run(self):
        if self.s.source == "demo":
            self._run_demo()
            return
        src = self.s.source
        is_file = os.path.isfile(src)
        is_image = is_file and src.lower().endswith(IMAGE_EXTS)
        period = 1.0 / max(self.s.max_fps, 1.0)
        backoff = 1.0
        while not self._stop.is_set():
            if is_image:
                frame = cv2.imread(src)
                if frame is None:
                    self._log("cannot read image")
                    time.sleep(self.s.reconnect_s)
                    continue
                self._log("serving static image")
                while not self._stop.is_set():
                    self._publish(frame, period)
                return
            cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                cap.release()
                self._log(f"open failed; retry in {backoff:.0f}s")
                time.sleep(backoff)
                backoff = min(backoff * 2, self.s.reconnect_s)
                continue
            backoff = 1.0
            vfps = cap.get(cv2.CAP_PROP_FPS)
            vperiod = 1.0 / vfps if vfps and vfps > 0 else 1.0 / 25.0
            self._log("opened video file" if is_file else "stream connected")
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    if is_file:  # loop local videos forever
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    break  # live stream dropped -> reconnect below
                self._publish(frame, vperiod if is_file else 0.0)
            cap.release()
            self._log("stream ended; reconnecting")
            time.sleep(self.s.reconnect_s)

    def _run_demo(self):
        self._log("synthetic demo source (15 fps)")
        period = 1.0 / 15.0
        t = 0
        while not self._stop.is_set():
            frame = np.full((720, 1280, 3), 30, np.uint8)
            x = int((t * 8) % 1280)
            cv2.rectangle(frame, (x, 300), (x + 120, 420), (60, 180, 90), -1)
            y = int((t * 5) % 720)
            cv2.circle(frame, (640, y), 40, (200, 120, 40), -1)
            cv2.putText(frame, "DEMO SOURCE", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
            self._publish(frame, period)
            t += 1
