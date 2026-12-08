"""Optional Prometheus metrics. Degrades to no-ops if prometheus_client missing."""
try:
    from prometheus_client import Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST
    _AVAILABLE = True
except Exception:
    _AVAILABLE = False
    generate_latest = None
    CONTENT_TYPE_LATEST = "text/plain"

if _AVAILABLE:
    INFERENCE_MS = Histogram("rva_inference_ms", "Inference latency ms",
                             buckets=(5,10,20,40,80,160,320))
    FRAMES = Counter("rva_frames_processed_total", "Frames processed")
    DETECTIONS = Counter("rva_detections_total", "Detections", ["cls"])
    OCCUPANCY = Gauge("rva_occupancy", "Current person occupancy")
    ENTRIES = Counter("rva_entries_total", "Entry count")
    EXITS = Counter("rva_exits_total", "Exit count")
else:
    class _N:
        def labels(self, *a, **k): return self
        def inc(self, *a, **k): pass
        def observe(self, *a, **k): pass
        def set(self, *a, **k): pass
    INFERENCE_MS = _N()
    FRAMES = _N()
    DETECTIONS = _N()
    OCCUPANCY = _N()
    ENTRIES = _N()
    EXITS = _N()


def available() -> bool:
    return _AVAILABLE


def render() -> bytes:
    if not _AVAILABLE:
        return b""
    return generate_latest()
