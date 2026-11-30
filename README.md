# retail-video-analysis

Real-time retail video analytics: Ultralytics **YOLO26** consuming live **RTSP**
streams from Cisco Meraki MV cameras, served through a web app that exposes
detections and streaming telemetry.

## Stack

- **Detector:** Ultralytics YOLO26 (`yolo26n` starter — swappable to s/m/l/x)
- **Input:** Meraki MV RTSP stream (RTSP enabled per-camera in Meraki dashboard)
- **Runtime:** Python 3.12 venv, Ultralytics, OpenCV
- **Target HW:** NVIDIA Jetson AGX Orin (TensorRT export planned)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install ultralytics
```

## Verified environment (Jetson AGX Orin, L4T R39.2.2 / CUDA 13.2)

- torch 2.15.0+cu132 / torchvision (PTX JIT → sm_87 iGPU, bf16 matmul 15.2 ms ≈ GPU)
- ultralytics 8.4.222, OpenCV 5.1.0
- `yolo26n.pt` CUDA inference: ~26 ms on a 1080p frame steady-state (~34 FPS)

Install torch from the cu132 index (PyPI aarch64 default is not the Tegra-good path):

```bash
pip install --pre torch torchvision --extra-index-url https://download.pytorch.org/whl/cu132
```

## Model

`models/` holds local weights (git-ignored — see `models/MANIFEST.md` for
provenance). Starter: `yolo26n.pt` from the Ultralytics assets release.

## Roadmap

- [ ] RTSP ingest → YOLO26 inference loop (OpenCV / GStreamer)
- [ ] Detection → structured telemetry (classes, counts, tracks, FPS)
- [ ] Meraki MV RTSP link provisioning via Meraki API
- [ ] Web app: live annotated stream + telemetry dashboard
- [ ] TensorRT engine export for Jetson deployment

## License note

Ultralytics is AGPL-3.0. Fine for internal use; a commercial license is
required if this ships in a closed-source product.
