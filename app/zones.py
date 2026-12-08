"""Zone definitions (polygons) and per-frame zone counting.

Zones are stored as a JSON list of objects:
  {"name": "entrance", "polygon": [[0.1,0.2],[0.3,0.2],...]}  (normalized 0..1)
"""
import json
import threading
from pathlib import Path

from .heatmap import GRID_W, GRID_H


class ZoneSet:
    def __init__(self, path: str):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.zones = []  # list of dict {name, polygon: [(x,y),...]}
        self.load()

    def load(self):
        try:
            if self.path.exists():
                data = json.loads(self.path.read_text())
                with self.lock:
                    self.zones = [{"name": z["name"],
                                   "polygon": [(float(p[0]), float(p[1])) for p in z["polygon"]]}
                                  for z in data]
        except Exception as e:
            print(f"[zones] load failed: {e}", flush=True)
            with self.lock:
                self.zones = []

    def save(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.lock:
                data = [{"name": z["name"],
                         "polygon": [[p[0], p[1]] for p in z["polygon"]]}
                        for z in self.zones]
            self.path.write_text(json.dumps(data, indent=2))
        except Exception as e:
            print(f"[zones] save failed: {e}", flush=True)

    def set_zones(self, zones):
        with self.lock:
            self.zones = [{"name": z["name"],
                           "polygon": [(float(p[0]), float(p[1])) for p in z["polygon"]]}
                          for z in zones]
        self.save()

    def snapshot(self):
        with self.lock:
            return [{"name": z["name"],
                     "polygon": [[p[0], p[1]] for p in z["polygon"]]}
                    for z in self.zones]

    @staticmethod
    def _point_in_poly(px, py, poly):
        # ray casting
        inside = False
        n = len(poly)
        j = n - 1
        for i in range(n):
            xi, yi = poly[i]
            xj, yj = poly[j]
            if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi):
                inside = not inside
            j = i
        return inside

    def count(self, dets, frame_shape):
        """Return {zone_name: count} for person detections."""
        h, w = frame_shape[:2]
        result = {}
        with self.lock:
            zones = list(self.zones)
        for z in zones:
            result[z["name"]] = 0
        for d in dets:
            if d.get("class") != "person":
                continue
            xyxy = d.get("xyxy")
            if not xyxy or len(xyxy) != 4:
                continue
            cx = (xyxy[0] + xyxy[2]) / 2.0 / w
            cy = (xyxy[1] + xyxy[3]) / 2.0 / h
            for z in zones:
                if self._point_in_poly(cx, cy, z["polygon"]):
                    result[z["name"]] += 1
        return result
