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
- Basket tracking: COCO `person` covers footfall zero-shot; basket detection
  needs a fine-tune (see Training-data plan — Universe basket sets are
  seed-size only).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
# Jetson only — Tegra-good torch (see Verified environment):
pip install --pre torch torchvision --extra-index-url https://download.pytorch.org/whl/cu132
```

## Run

```bash
cp .env.example .env            # then edit
RVA_SOURCE=rtsp://user:pass@camera/stream python -m app.webapp
# camera-less bring-up:
RVA_SOURCE=demo python -m app.webapp
RVA_SOURCE=/path/to/clip.mp4 python -m app.webapp
```

Open `http://<host>:8099/`.

## Configuration (env or .env)

| Var | Default | Meaning |
|---|---|---|
| `RVA_SOURCE` | `demo` | `rtsp://...`, image/video path, or `demo` |
| `RVA_MODEL` | `models/yolo26n.pt` | weights (git-ignored, see `models/MANIFEST.md`) |
| `RVA_CONF` | `0.25` | confidence threshold |
| `RVA_IMGSZ` | `640` | inference size |
| `RVA_DEVICE` | `0` | cuda device, or `cpu` |
| `RVA_PORT` | `8099` | web port (8000-8002 reserved for vLLM on this host) |
| `RVA_MAX_FPS` | `30` | static-image source rate cap |
| `RVA_RECONNECT_S` | `5` | RTSP reconnect backoff cap |
| `RVA_TZ_OFFSET_H` | `9` | hour offset for footfall time-of-day filters (JST, no DST) |

## Verified environment (Jetson AGX Orin, L4T R39.2.2 / CUDA 13.2)

- torch 2.15.0+cu132 / torchvision (PTX JIT → sm_87 iGPU, bf16 matmul 15.2 ms ≈ GPU)
- ultralytics 8.4.222, OpenCV 5.1.0
- `yolo26n.pt` CUDA inference: ~26 ms/1080p raw; full pipeline measured at
  ~24 FPS (inference + track + render + JPEG) in the webapp smoke test

## Model

`models/` holds local weights (git-ignored — see `models/MANIFEST.md` for
provenance). Starter: `yolo26n.pt` from the Ultralytics assets release.

## Training-data plan (for retail fine-tuning)

COCO-pretrained YOLO26 already gives person/backpack/handbag/suitcase zero-shot —
enough for footfall and dwell baselines. Fine-tune when we need retail-specific
classes:

| Need | Dataset | Source | Notes |
|---|---|---|---|
| Shelf products (dense) | SKU-110K — 11.7K imgs, 1.7M boxes, single class `object` | Auto-downloads via `data=SKU-110K.yaml` (13.6 GB) | Academic/non-commercial license — research only |
| Shopping cart / basket / corral | Roboflow Universe cart collections (e.g. Shopping Cart Dataset, CC BY 4.0) | `universe.roboflow.com` — exports native YOLO26 TXT | Small sets; good seed, add own frames |
| Checkout / product use-case packs | Roboflow Universe product-detection collections | `universe.roboflow.com/use-cases/product-detection` | License varies per dataset — check per pack |
| Person/queue scene variety | Open Images V7 (`Person`, `Shopping cart`, ...) | Google — export via FiftyOne to YOLO | Class mapping needed |

Sizing rule of thumb: ~1.5-3k labeled images per new class for a YOLO26n/s
fine-tune. Roboflow sets land directly in YOLO26 format; SKU-110K converts via
the Ultralytics download script. Training on the Orin is feasible (systemd-run
`MemoryMax=48G` escape for the Hermes cgroup), or train in the cloud and drop
weights into `models/`.

Note: this host's egress goes through Cisco Secure Access TLS inspection. The
Cisco root is trusted system-wide, but Python's requests uses its own certifi
bundle — set `REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt` (already
in `.env`) for any Python HTTP to intercepted domains.

## Roadmap

- [x] RTSP ingest → YOLO26 inference loop (freshest-frame, auto-reconnect)
- [x] Detection → structured telemetry (classes, counts, tracks, FPS)
- [x] Web app: live annotated stream + telemetry dashboard (MJPEG + WS)
- [x] Footfall heatmap + busiest-times-of-day history (SQLite-backed)
- [ ] Meraki MV RTSP link provisioning via Meraki API (camera offline)
- [ ] Basket fine-tune (seed set downloaded; needs self-collected frames)
- [ ] Zone polygons for per-region queue counts
- [ ] TensorRT engine export for Jetson deployment

## License note

Ultralytics is AGPL-3.0. Fine for internal use; a commercial license is
required if this ships in a closed-source product.
