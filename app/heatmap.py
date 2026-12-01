"""Where-busiest: cumulative person-centroid heatmap on a normalized grid."""
import threading

GRID_W = 32
GRID_H = 18


def cell_index(xyxy, h, w, grid_w: int = GRID_W, grid_h: int = GRID_H):
    """Map a bbox to (grid_y, grid_x) of its centroid cell, or None."""
    if not xyxy or len(xyxy) != 4:
        return None
    x1, y1, x2, y2 = xyxy
    gx = min(grid_w - 1, max(0, int((x1 + x2) / 2 / w * grid_w)))
    gy = min(grid_h - 1, max(0, int((y1 + y2) / 2 / h * grid_h)))
    return gy, gx


class Heatmap:
    def __init__(self, grid_w: int = GRID_W, grid_h: int = GRID_H, classes=("person",)):
        self.grid_w = grid_w
        self.grid_h = grid_h
        self.classes = set(classes)
        self.lock = threading.Lock()
        self.grid = [[0.0] * grid_w for _ in range(grid_h)]

    def update(self, dets: list, frame_shape):
        h, w = frame_shape[:2]
        rows = []
        for d in dets:
            if d["class"] not in self.classes or not d.get("xyxy"):
                continue
            x1, y1, x2, y2 = d["xyxy"]
            gx = min(self.grid_w - 1, max(0, int((x1 + x2) / 2 / w * self.grid_w)))
            gy = min(self.grid_h - 1, max(0, int((y1 + y2) / 2 / h * self.grid_h)))
            rows.append((gy, gx))
        if not rows:
            return
        with self.lock:
            for gy, gx in rows:
                self.grid[gy][gx] += 1.0

    def snapshot(self) -> dict:
        with self.lock:
            peak = max(max(r) for r in self.grid)
            cells = [[round(v / peak, 4) if peak else 0.0 for v in r] for r in self.grid]
            return {"grid_w": self.grid_w, "grid_h": self.grid_h,
                    "peak": round(peak, 1), "cells": cells}
