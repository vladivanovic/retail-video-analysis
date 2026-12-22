"""Per-track dwell time: how long each person has stood in their current spot.

Grid cells match the heatmap grid. A "spot" ends when the track's centroid
changes cell or the track goes stale (left the frame).
"""
import threading
import time

from .heatmap import GRID_H, GRID_W


class DwellTracker:
    def __init__(self, grid_w: int = GRID_W, grid_h: int = GRID_H,
                 stale_s: float = 30.0, classes=("person",),
                 max_departed: int = 5000,
                 hysteresis_s: float = 1.8):
        self.grid_w = grid_w
        self.grid_h = grid_h
        self.stale_s = stale_s
        self.classes = set(classes)
        self.max_departed = max_departed
        self.hysteresis_s = hysteresis_s
        self.lock = threading.Lock()
        self.tracks = {}    # id -> state dict (currently in frame)
        self.departed = {}  # id -> summary dict (left the frame)

    def _cell(self, xyxy, h, w):
        if not xyxy or len(xyxy) != 4:
            return None
        x1, y1, x2, y2 = xyxy
        gx = min(self.grid_w - 1, max(0, int((x1 + x2) / 2 / w * self.grid_w)))
        gy = min(self.grid_h - 1, max(0, int((y1 + y2) / 2 / h * self.grid_h)))
        return gx, gy

    def update(self, dets: list, frame_shape) -> dict:
        """Feed one frame's detections; returns {track_id: seconds_in_current_spot}."""
        h, w = frame_shape[:2]
        now = time.time()
        events = {}
        with self.lock:
            seen = set()
            for d in dets:
                if d["class"] not in self.classes or d["id"] is None:
                    continue
                cell = self._cell(d.get("xyxy"), h, w)
                if cell is None:
                    continue
                tid = d["id"]
                seen.add(tid)
                t = self.tracks.get(tid)
                if t is None:
                    t = self.tracks[tid] = {"first": now, "last": now,
                                            "cell": cell, "cell_since": now,
                                            "max_cell_s": 0.0,
                                            "pending": None, "pending_since": None}
                else:
                    t["last"] = now
                    if cell != t["cell"]:
                        # hysteresis: require sustained cell for hysteresis_s before switching spot
                        if t.get("pending") != cell:
                            t["pending"] = cell
                            t["pending_since"] = now
                        elif now - (t.get("pending_since") or now) >= self.hysteresis_s:
                            t["max_cell_s"] = max(t["max_cell_s"], now - t["cell_since"])
                            t["cell"], t["cell_since"] = cell, now
                            t["pending"] = None
                            t["pending_since"] = None
                    else:
                        # back to current cell -> clear pending
                        t["pending"] = None
                        t["pending_since"] = None
                events[tid] = now - t["cell_since"]
            for tid in [k for k, v in self.tracks.items()
                        if now - v["last"] > self.stale_s]:
                t = self.tracks.pop(tid)
                t["max_cell_s"] = max(t["max_cell_s"], t["last"] - t["cell_since"])
                self.departed[tid] = {"total_s": round(t["last"] - t["first"], 1),
                                      "max_cell_s": round(t["max_cell_s"], 1)}
            if len(self.departed) > self.max_departed:  # keep the longest-staying half
                newest = sorted(self.departed.items(),
                                key=lambda kv: kv[1]["total_s"] * -1)[:self.max_departed // 2]
                self.departed = dict(newest)
        return events

    def snapshot(self) -> dict:
        with self.lock:
            now = time.time()
            active = [{"id": tid,
                       "current_spot_s": round(now - t["cell_since"], 1),
                       "in_view_s": round(now - t["first"], 1),
                       "longest_spot_s": round(max(t["max_cell_s"],
                                                   now - t["cell_since"]), 1)}
                      for tid, t in self.tracks.items()]
            active.sort(key=lambda a: -a["current_spot_s"])
            dep = list(self.departed.values())
            return {"active": active,
                    "longest_current_stay_s": active[0]["current_spot_s"] if active else 0.0,
                    "avg_visit_s": round(sum(d["total_s"] for d in dep) / len(dep), 1) if dep else 0.0,
                    "departed_visits": len(dep)}
