"""Rolling telemetry: FPS, latency, per-class counts, unique tracks."""
import threading
import time
from collections import deque


class Telemetry:
    def __init__(self, window_s: float = 60.0):
        self.lock = threading.Lock()
        self.started = time.time()
        self.window_s = window_s
        self.window = deque()          # (ts, class) detection events
        self.frames = 0
        self.infer_ms_ema = 0.0
        self.infer_fps_ema = 0.0
        self.unique_ids = set()
        self.last_counts = {}

    def update(self, dets: list, infer_ms: float):
        now = time.time()
        with self.lock:
            self.frames += 1
            fps = 1000.0 / max(infer_ms, 1e-6)
            self.infer_fps_ema = fps if self.frames == 1 else 0.9 * self.infer_fps_ema + 0.1 * fps
            self.infer_ms_ema = infer_ms if self.frames == 1 else 0.9 * self.infer_ms_ema + 0.1 * infer_ms
            for d in dets:
                self.window.append((now, d["class"]))
                if d["id"] is not None:
                    self.unique_ids.add(d["id"])
            self.last_counts = {c: sum(1 for d in dets if d["class"] == c)
                                for c in {d["class"] for d in dets}}
            self._trim(now)

    def _trim(self, now: float):
        cutoff = now - self.window_s
        while self.window and self.window[0][0] < cutoff:
            self.window.popleft()

    def snapshot(self) -> dict:
        with self.lock:
            now = time.time()
            self._trim(now)
            window_counts = {}
            for _, c in self.window:
                window_counts[c] = window_counts.get(c, 0) + 1
            return {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(now)) + "Z",
                "uptime_s": round(now - self.started, 1),
                "frames_processed": self.frames,
                "inference_ms": round(self.infer_ms_ema, 1),
                "infer_fps": round(self.infer_fps_ema, 2),
                "current_counts": self.last_counts,
                "window_60s_detections": window_counts,
                "unique_tracks_seen": len(self.unique_ids),
            }
