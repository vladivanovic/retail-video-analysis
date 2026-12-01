"""Settings from environment (optionally .env in project root), no extra deps."""
import os
from dataclasses import dataclass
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


@dataclass
class Settings:
    source: str        # rtsp://... | /path/file.jpg|.mp4 | demo
    model: str
    conf: float
    imgsz: int
    device: str        # "0" (cuda:0) | "cpu"
    classes: str       # comma-separated allowlist, empty = all model classes
    port: int
    max_fps: float
    reconnect_s: float


def load_settings() -> Settings:
    return Settings(
        source=os.getenv("RVA_SOURCE", "demo"),
        model=os.getenv("RVA_MODEL", "models/yolo26n.pt"),
        conf=float(os.getenv("RVA_CONF", "0.25")),
        imgsz=int(os.getenv("RVA_IMGSZ", "640")),
        device=os.getenv("RVA_DEVICE", "0"),
        classes=os.getenv("RVA_CLASSES", ""),
        port=int(os.getenv("RVA_PORT", "8099")),
        max_fps=float(os.getenv("RVA_MAX_FPS", "30")),
        reconnect_s=float(os.getenv("RVA_RECONNECT_S", "5")),
    )
