"""SQLite persistence: per-minute class counts + unique-track first-seen events.

Powers the busiest-times-of-day line. One writer thread, batched commits.
"""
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
"""


class Store(threading.Thread):
    def __init__(self, db_path: Path = DB_PATH):
        super().__init__(daemon=True, name="store")
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.executescript(SCHEMA)
        self.conn.commit()
        self.q = queue.Queue()
        self._seen = set()
        self._stop = threading.Event()

    def record(self, dets: list):
        if dets:
            self.q.put((time.time(), dets))

    def stop(self):
        self._stop.set()

    def run(self):
        while not (self._stop.is_set() and self.q.empty()):
            try:
                ts, dets = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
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
