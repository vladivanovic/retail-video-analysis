# retail-video-analysis

Real-time retail video analytics: Ultralytics **YOLO26** consuming live **RTSP**
streams from Cisco Meraki MV cameras, served through a web app that exposes
detections and streaming telemetry.

## Architecture

```
source (RTSP | file | demo)  →  FrameSource thread (freshest-frame, reconnect)
                             →  Detector thread (YOLO26 + ByteTrack, GPU)
                             →  annotated JPEG + Telemetry (rolling 60 s window)
FastAPI:  GET /            dashboard
          GET /video.mjpg  annotated MJPEG stream
          GET /api/telemetry   JSON snapshot
          WS  /ws          telemetry push @2 Hz
```

The pipeline always infers on the newest frame and skips stale ones, so a slow
model never builds a backlog. RTSP URLs are never logged with credentials.

## Footfall analytics

- **Where-busiest:** cumulative person-centroid heatmap (32×18 grid), served at
  `/api/heatmap` and overlaid on the live stream in the dashboard.
- **When-busiest:** per-minute class counts + unique-track first-seens persisted
  to `data/telemetry.db` (SQLite, git-ignored); `/api/history?hours=24` returns
  hourly series — rendered as the "busiest times of day" line chart.
- Basket tracking: out of scope (person-only analytics).

## Setup

```bash
# One-shot (detects macOS vs Jetson):
./setup.sh

# Or manually:
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt          # macOS / CPU
# Jetson only:
pip install -r requirements-jetson.txt
```

Model weights are git-ignored; download `models/yolo26n.pt` per `models/MANIFEST.md`
(or let Ultralytics fetch it on first run).

## Run

```bash
cp .env.example .env            # then edit
RVA_SOURCE=rtsp://user:pass@camera/stream python -m app.webapp
# camera-less bring-up:
RVA_SOURCE=demo python -m app.webapp
RVA_SOURCE=/path/to/clip.mp4 python -m app.webapp

# Override any setting via flags (e.g. on a Mac without CUDA):
python -m app.webapp --device mps --source demo --port 8099
```

Open `http://<host>:8099/`.

## Configuration (env or .env)

| Var | Default | Meaning |
|---|---|---|
| `RVA_SOURCE` | `demo` | `rtsp://...`, image/video path, or `demo` |
| `RVA_MODEL` | `models/yolo26n.pt` | weights (git-ignored, see `models/MANIFEST.md`) |
| `RVA_CONF` | `0.25` | confidence threshold (raise to `0.3`–`0.4` to drop borderline false positives) |
| `RVA_CLASSES` | `person` | comma-separated class allowlist. Defaults to `person` (non-people filtered out). Empty = all COCO classes. |
| `RVA_IMGSZ` | `640` | inference size |
| `RVA_DEVICE` | auto | cuda device (`0`), `cpu`, or `mps` (Apple Metal). Empty/auto → `0` if CUDA available else `cpu` |
| `RVA_PORT` | `8099` | web port (8000-8002 reserved for vLLM on this host) |
| `RVA_MAX_FPS` | `30` | static-image source rate cap |
| `RVA_RECONNECT_S` | `5` | RTSP reconnect backoff cap |
| `RVA_TZ_OFFSET_H` | `9` | hour offset for footfall time-of-day filters (JST, no DST) |
| `RVA_LINE_AXIS` | `y` | entry/exit tripwire axis (`x` or `y`) |
| `RVA_LINE_POSITION` | `0.5` | entry/exit tripwire normalized position |

## Verified environment (Jetson AGX Orin, L4T R39.2.2 / CUDA 13.2)

- torch 2.15.0+cu132 / torchvision (PTX JIT → sm_87 iGPU, bf16 matmul 15.2 ms ≈ GPU)
- ultralytics 8.4.222, OpenCV 5.1.0
- `yolo26n.pt` CUDA inference: ~26 ms/1080p raw; full pipeline measured at
  ~24 FPS (inference + track + render + JPEG) in the webapp smoke test

## Model

`models/` holds local weights (git-ignored — see `models/MANIFEST.md` for
provenance). Starter: `yolo26n.pt` from the Ultralytics assets release.

## Roadmap

- [x] RTSP ingest → YOLO26 inference loop (freshest-frame, auto-reconnect)
- [x] Detection → structured telemetry (classes, counts, tracks, FPS)
- [x] Web app: live annotated stream + telemetry dashboard (MJPEG + WS)
- [x] Footfall heatmap + busiest-times-of-day history (SQLite-backed)
- [x] Entry/exit line counting
- [x] Zone polygons (JSON via /admin) with per-zone counts
- [x] Alerting (webhook + email) via /admin
- [x] Occupancy vs capacity tracking
- [x] Data retention & rollup (configurable days)
- [x] Prometheus metrics endpoint (/metrics)
- [x] Privacy mode (blur/box)
- [x] CoreML export utility (app/export.py)
- [x] Adaptive inference size + dynamic JPEG quality
- [x] Multiprocessing detector (optional)
- [x] Dockerfile + docker-compose
- [x] Unit tests
- [ ] Meraki MV RTSP link provisioning via Meraki API (camera offline)
- [ ] Zone polygon graphical editor (currently JSON via /admin)
- [ ] Cross-session re-identification (heuristic, optional, experimental)
- [ ] Report export (CSV/PDF) + scheduled digest
- [ ] Multi-camera support
- [ ] TensorRT engine export for Jetson deployment
- [ ] Admin authentication (plan: session cookie + bcrypt password in data/admin.json; protect /admin and /api/* config endpoints; env RVA_ADMIN_USER/RVA_ADMIN_PASS bootstrap)

## License note

Ultralytics is AGPL-3.0. Fine for internal use; a commercial license is
required if this ships in a closed-source product.
