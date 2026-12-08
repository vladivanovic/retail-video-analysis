"""Entry/exit counting via a virtual tripwire line.

A horizontal or vertical line at a normalized position; a tracked person
crossing it in one direction counts as an entry, the other as an exit.
"""
import threading
import time


class LineCounter:
    def __init__(self, orientation: str = "horizontal", position: float = 0.5,
                 axis: str = "y"):
        # orientation kept for compat; we use axis + position
        self.axis = axis          # "x" or "y"
        self.position = float(position)
        self.lock = threading.Lock()
        self.entries = 0
        self.exits = 0
        self._side = {}           # track_id -> last side (-1/0/1)
        self._last_reset_day = None

    def update(self, dets, frame_shape):
        h, w = frame_shape[:2]
        with self.lock:
            seen = set()
            for d in dets:
                if d.get("class") != "person" or d.get("id") is None:
                    continue
                xyxy = d.get("xyxy")
                if not xyxy or len(xyxy) != 4:
                    continue
                if self.axis == "y":
                    coord = ((xyxy[1] + xyxy[3]) / 2.0) / h
                else:
                    coord = ((xyxy[0] + xyxy[2]) / 2.0) / w
                side = -1 if coord < self.position else (1 if coord > self.position else 0)
                tid = d["id"]
                seen.add(tid)
                prev = self._side.get(tid)
                if prev is not None and prev != 0 and side != 0 and prev != side:
                    if side > prev:   # moving down/right
                        self.entries += 1
                    else:
                        self.exits += 1
                if side != 0:
                    self._side[tid] = side
            # prune stale tracks
            for tid in [t for t in self._side if t not in seen]:
                del self._side[tid]

    def snapshot(self):
        with self.lock:
            return {"entries": self.entries, "exits": self.exits,
                    "net": self.entries - self.exits,
                    "axis": self.axis, "position": self.position}

    def reset(self):
        with self.lock:
            self.entries = 0
            self.exits = 0
            self._side.clear()
