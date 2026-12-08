"""SQLite persistence: per-minute class counts + unique-track first-seen events.

Powers the busiest-times-of-day line. One writer thread, batched commits.
"""
import os
import queue
import sqlite3
import threading
import time
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "telemetry.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS minute_counts(
  bucket INTEGER,
  cls TEXT,
  n INTEGER,
  PRIMARY KEY(bucket, cls)
);
CREATE TABLE IF NOT EXISTS track_events(
  ts INTEGER,
  track_id INTEGER,
  cls TEXT,
  event TEXT
);
CREATE INDEX IF NOT EXISTS idx_te_ts ON track_events(ts);
CREATE INDEX IF NOT EXISTS idx_mc_bucket ON minute_counts(bucket);
CREATE TABLE IF NOT EXISTS cell_counts(
  bucket INTEGER,      -- minute epoch (UTC)
  cell_idx INTEGER,    -- gy * GRID_W + gx
  n INTEGER,
  PRIMARY KEY(bucket, cell_idx)
);
CREATE INDEX IF NOT EXISTS idx_cc_bucket ON cell_counts(bucket);

CREATE TABLE IF NOT EXISTS meraki_orgs(
  id TEXT PRIMARY KEY,
  name TEXT,
  url TEXT
);
CREATE TABLE IF NOT EXISTS meraki_networks(
  id TEXT PRIMARY KEY,
  org_id TEXT,
  name TEXT,
  product_types TEXT,
  timezone TEXT
);
CREATE TABLE IF NOT EXISTS meraki_devices(
  serial TEXT PRIMARY KEY,
  network_id TEXT,
  name TEXT,
  model TEXT,
  mac TEXT,
  lan_ip TEXT,
  firmware TEXT
);

"""


class Store(threading.Thread):
    def __init__(self, db_path: Path = DB_PATH, tz_offset_h: int = None):
        super().__init__(daemon=True, name="store")
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.executescript(SCHEMA)
        # Schema versioning via PRAGMA user_version (bump when schema changes).
        ver = self.conn.execute("PRAGMA user_version").fetchone()[0]
        if ver == 0:
            self.conn.execute("PRAGMA user_version = 1")
            self.conn.commit()
        # Migration hook: add future version steps here.
        self._schema_version = self.conn.execute("PRAGMA user_version").fetchone()[0]
        self.q = queue.Queue()
        self._seen = set()
        self._stop = threading.Event()
        if tz_offset_h is None:
            tz_offset_h = int(os.getenv("RVA_TZ_OFFSET_H", "9"))
        self.tz_offset_h = int(tz_offset_h)

    def record(self, dets: list):
        if dets:
            self.q.put(("dets", time.time(), dets))

    def record_cells(self, deltas: dict, minute_bucket: int):
        if deltas:
            self.q.put(("cells", minute_bucket, dict(deltas)))

    def stop(self):
        self._stop.set()

    def run(self):
        while not (self._stop.is_set() and self.q.empty()):
            try:
                item = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            if item[0] == "cells":
                _, cbucket, deltas = item
                cur = self.conn.cursor()
                cur.executemany(
                    "INSERT INTO cell_counts(bucket, cell_idx, n) VALUES(?,?,?) "
                    "ON CONFLICT(bucket, cell_idx) DO UPDATE SET n = n + excluded.n",
                    [(cbucket, i, n) for i, n in deltas.items()],
                )
                self.conn.commit()
                continue
            _, ts, dets = item
            bucket = int(ts // 60) * 60
            counts = {}
            events = []
            for d in dets:
                counts[d["class"]] = counts.get(d["class"], 0) + 1
                key = (d["id"], d["class"])
                if d["id"] is not None and key not in self._seen:
                    self._seen.add(key)
                    events.append((int(ts), d["id"], d["class"], "first_seen"))
            if len(self._seen) > 100_000:  # trackers recycle ids; cap memory
                self._seen.clear()
            cur = self.conn.cursor()
            cur.executemany(
                "INSERT INTO minute_counts(bucket, cls, n) VALUES(?,?,?) "
                "ON CONFLICT(bucket, cls) DO UPDATE SET n = n + excluded.n",
                [(bucket, c, n) for c, n in counts.items()],
            )
            if events:
                cur.executemany(
                    "INSERT INTO track_events(ts, track_id, cls, event) VALUES(?,?,?,?)",
                    events,
                )
            self.conn.commit()

    def history(self, hours: int = 24) -> dict:
        since = int(time.time()) - hours * 3600
        cur = self.conn.cursor()
        cur.execute(
            "SELECT bucket/3600*3600 AS h, cls, SUM(n) FROM minute_counts "
            "WHERE bucket >= ? GROUP BY h, cls ORDER BY h",
            (since,),
        )
        per_class = {}
        for h, cls, n in cur.fetchall():
            per_class.setdefault(cls, []).append({"ts": h, "n": n})
        cur.execute(
            "SELECT ts/3600*3600 AS h, COUNT(DISTINCT track_id) FROM track_events "
            "WHERE ts >= ? GROUP BY h ORDER BY h",
            (since,),
        )
        uniques = [{"ts": h, "n": n} for h, n in cur.fetchall()]
        return {"hours": hours, "per_class": per_class, "unique_tracks_per_hour": uniques}

    def footfall(self, from_hour: int, to_hour: int, days: int) -> dict:
        """Time-windowed heatmap grid + people stats over the last `days` days.

        Hour-of-day is JST (tz offset, no DST). from_hour == to_hour = full day;
        to_hour < from_hour wraps past midnight.
        """
        from .heatmap import GRID_H, GRID_W

        now = int(time.time())
        since = now - days * 86400
        off = int(self.tz_offset_h)

        if from_hour == to_hour:
            allowed = list(range(24))
        elif from_hour < to_hour:
            allowed = list(range(from_hour, to_hour))
        else:
            allowed = list(range(from_hour, 24)) + list(range(0, to_hour))
        placeholders = ",".join("?" for _ in allowed)

        cur = self.conn.cursor()
        cur.execute(
            "SELECT cell_idx, SUM(n) FROM cell_counts "
            "WHERE bucket >= ? AND ((bucket/3600 + ?) % 24) IN (" + placeholders + ") "
            "GROUP BY cell_idx",
            (since, off, *allowed),
        )
        grid = [[0] * GRID_W for _ in range(GRID_H)]
        total, peak, busiest_cell = 0, 0, None
        for idx, n in cur.fetchall():
            gy, gx = divmod(idx, GRID_W)
            grid[gy][gx] = n
            total += n
            if n > peak:
                peak, busiest_cell = n, {"y": gy, "x": gx}
        cur.execute(
            "SELECT ((bucket/3600 + ?) % 24) AS h, SUM(n) FROM cell_counts "
            "WHERE bucket >= ? AND ((bucket/3600 + ?) % 24) IN (" + placeholders + ") "
            "GROUP BY h ORDER BY h",
            (off, since, off, *allowed),
        )
        per_hour = [{"h": h, "n": n} for h, n in cur.fetchall()]
        busiest_hour = max(per_hour, key=lambda p: p["n"])["h"] if per_hour else None
        cur.execute(
            "SELECT COUNT(DISTINCT track_id) FROM track_events "
            "WHERE ts >= ? AND ((ts/3600 + ?) % 24) IN (" + placeholders + ")",
            (since, off, *allowed),
        )
        uniq = cur.fetchone()[0]
        return {"grid_w": GRID_W, "grid_h": GRID_H, "cells": grid, "peak": peak,
                "total_detections": total, "unique_tracks": uniq,
                "per_hour": per_hour, "busiest_hour": busiest_hour,
                "busiest_cell": busiest_cell, "from_hour": from_hour,
                "to_hour": to_hour, "days": days}
