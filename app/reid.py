"""Optional appearance-based re-identification (heuristic).

Uses a coarse HSV colour histogram + aspect ratio as a descriptor and matches
new tracks against a daily gallery of departed tracks. Enable with RVA_REID=1.
This is NOT a production re-ID model; expect false positives/negatives.
"""
import threading
import time
import numpy as np

try:
    import cv2
except Exception:
    cv2 = None


class ReIDGallery:
    def __init__(self, ttl_s: float = 86400.0, threshold: float = 0.70,
                 model_path: str = ""):
        self.model_path = model_path
        self._model = None  # real re-ID model hook (not yet wired)
        self.ttl_s = ttl_s
        self.threshold = threshold
        self.lock = threading.Lock()
        self.gallery = {}   # visitor_id -> {"desc": np.ndarray, "last": ts}
        self._next = 1
        self.track_to_visitor = {}

    @staticmethod
    def descriptor(frame, xyxy):
        if cv2 is None:
            return None
        x1, y1, x2, y2 = [int(v) for v in xyxy]
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        roi = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        ar = (x2 - x1) / max(1, (y2 - y1))
        desc = np.concatenate([hist.flatten(), np.array([ar], dtype=np.float32)])
        n = np.linalg.norm(desc)
        if n > 0:
            desc = desc / n
        return desc

    def _cosine(self, a, b):
        if a is None or b is None or a.shape != b.shape:
            return 0.0
        return float(np.dot(a, b))

    def assign(self, frame, dets):
        """Return dict track_id -> visitor_id for person dets."""
        now = time.time()
        result = {}
        with self.lock:
            # expire old gallery entries
            for vid in [v for v, g in self.gallery.items() if now - g["last"] > self.ttl_s]:
                del self.gallery[vid]
            seen_tracks = set()
            for d in dets:
                if d.get("class") != "person" or d.get("id") is None:
                    continue
                tid = d["id"]
                seen_tracks.add(tid)
                if tid in self.track_to_visitor:
                    vid = self.track_to_visitor[tid]
                    if vid in self.gallery:
                        self.gallery[vid]["last"] = now
                    result[tid] = vid
                    continue
                desc = self.descriptor(frame, d["xyxy"])
                # match against gallery
                best_vid, best_sim = None, self.threshold
                for vid, g in self.gallery.items():
                    sim = self._cosine(desc, g["desc"])
                    if sim > best_sim:
                        best_sim, best_vid = sim, vid
                if best_vid is not None:
                    vid = best_vid
                    self.gallery[vid]["desc"] = desc if desc is not None else self.gallery[vid]["desc"]
                    self.gallery[vid]["last"] = now
                else:
                    vid = self._next
                    self._next += 1
                    self.gallery[vid] = {"desc": desc, "last": now}
                self.track_to_visitor[tid] = vid
                result[tid] = vid
            # prune track map for departed tracks (keep gallery)
            for tid in [t for t in self.track_to_visitor if t not in seen_tracks]:
                del self.track_to_visitor[tid]
        return result

    def unique_count(self):
        with self.lock:
            return len(self.gallery)
