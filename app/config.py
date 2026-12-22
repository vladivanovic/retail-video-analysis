"""Settings from environment (optionally .env in project root), no extra deps."""
import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv() -> None:
    env = Path(__file__).resolve().parent.parent / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


def _cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _env_int(name: str, default: int) -> int:
    v = os.getenv(name, "").strip()
    if not v:
        return default
    try:
        return int(v)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    v = os.getenv(name, "").strip()
    if not v:
        return default
    try:
        return float(v)
    except ValueError:
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    v = os.getenv(name, "").strip().lower()
    if not v:
        return default
    return v in ("1", "true", "yes", "on")


@dataclass
class Settings:
    source: str
    model: str
    conf: float
    imgsz: int          # 0 = adaptive
    device: str
    classes: str
    port: int
    max_fps: float
    reconnect_s: float
    tz_offset_h: int
    # Analytics
    capacity: int = 0            # 0 = disabled
    tracker: str = "bytetrack.yaml"
    zones_file: str = "data/zones.json"
    retention_days: int = 30
    reid: bool = False
    reid_ttl_s: int = 1800
    reid_model: str = ""   # path to a real re-ID model (optional; heuristic fallback)
    privacy: str = "none"       # none | blur | box
    # Entry/exit tripwire
    line_axis: str = "y"        # "x" or "y"
    line_position: float = 0.5
    dwell_hysteresis_s: float = 1.8
    # Performance
    export: str = ""            # "" | coreml
    jpeg_quality: int = 80
    adaptive_imgsz: bool = True
    # Alerting
    alerts_file: str = "data/alerts.json"
    alert_check_s: float = 10.0
    # Multiprocessing
    use_mp: bool = True
    # Metrics
    metrics: bool = True


def load_settings() -> Settings:
    _dev = os.getenv("RVA_DEVICE", "").strip()
    if not _dev:
        _dev = "0" if _cuda_available() else "cpu"
    elif _dev == "0" and not _cuda_available():
        print("[config] CUDA not available; falling back to CPU "
              "(set RVA_DEVICE=mps for Apple Metal)", flush=True)
        _dev = "cpu"
    _conf = _env_float("RVA_CONF", 0.25)
    if not (0.0 <= _conf <= 1.0):
        print(f"[config] RVA_CONF out of range ({_conf}); clamping to 0.25", flush=True)
        _conf = 0.25
    _imgsz = _env_int("RVA_IMGSZ", 640)
    if _imgsz not in (0, 320, 416, 480, 640, 960, 1280) and _imgsz != 0:
        # allow any positive but warn if unusual
        if _imgsz < 0:
            print(f"[config] RVA_IMGSZ invalid ({_imgsz}); using 640", flush=True)
            _imgsz = 640
    _port = _env_int("RVA_PORT", 8099)
    if not (1024 <= _port <= 65535):
        print(f"[config] RVA_PORT out of range ({_port}); using 8099", flush=True)
        _port = 8099
    _max_fps = _env_float("RVA_MAX_FPS", 30.0)
    if _max_fps <= 0:
        _max_fps = 30.0
    _reconnect = _env_float("RVA_RECONNECT_S", 5.0)
    if _reconnect <= 0:
        _reconnect = 5.0
    _cap = _env_int("RVA_CAPACITY", 0)
    if _cap < 0:
        _cap = 0
    _jq = _env_int("RVA_JPEG_QUALITY", 80)
    if not (10 <= _jq <= 100):
        _jq = 80
    _ret = _env_int("RVA_RETENTION_DAYS", 30)
    if _ret < 1:
        _ret = 30
    _line_pos = _env_float("RVA_LINE_POSITION", 0.5)
    if not (0.0 <= _line_pos <= 1.0):
        _line_pos = 0.5
    _line_axis = os.getenv("RVA_LINE_AXIS", "y")
    if _line_axis not in ("x", "y"):
        _line_axis = "y"
    return Settings(
        source=os.getenv("RVA_SOURCE", "demo"),
        model=os.getenv("RVA_MODEL", "models/yolo26n.pt"),
        conf=_conf,
        imgsz=_imgsz,
        device=_dev,
        # permanent person-only (retail footfall): blank/empty in .env means "person"
        classes=(os.getenv("RVA_CLASSES", "person").strip() or "person"),
        port=_port,
        max_fps=_max_fps,
        reconnect_s=_reconnect,
        tz_offset_h=_env_int("RVA_TZ_OFFSET_H", 9),
        capacity=_cap,
        tracker=os.getenv("RVA_TRACKER", "bytetrack.yaml"),
        zones_file=os.getenv("RVA_ZONES_FILE", "data/zones.json"),
        retention_days=_ret,
        reid=_env_bool("RVA_REID", False),
        reid_ttl_s=_env_int("RVA_REID_TTL_S", 1800),
        reid_model=os.getenv("RVA_REID_MODEL", ""),
        privacy=os.getenv("RVA_PRIVACY", "none"),
        line_axis=_line_axis,
        line_position=_line_pos,
        dwell_hysteresis_s=_env_float("RVA_DWELL_HYSTERESIS_S", 1.8),
        export=os.getenv("RVA_EXPORT", ""),
        jpeg_quality=_jq,
        adaptive_imgsz=_env_bool("RVA_ADAPTIVE_IMGSZ", True),
        alerts_file=os.getenv("RVA_ALERTS_FILE", "data/alerts.json"),
        alert_check_s=_env_float("RVA_ALERT_CHECK_S", 10.0),
        use_mp=_env_bool("RVA_USE_MP", True),
        metrics=_env_bool("RVA_METRICS", True),
    )
