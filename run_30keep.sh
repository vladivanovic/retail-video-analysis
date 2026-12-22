#!/usr/bin/env bash
# run_30keep.sh — 30-min ReID keep for event (toilet/coffee round-trip)
# Usage: ./run_30keep.sh   (from repo root)
set -euo pipefail
cd "$(dirname "$0")"

# --- Camera ---
export RVA_SOURCE="${RVA_SOURCE:-rtsp://192.168.109.5:9000/live}"
export RVA_PORT="${RVA_PORT:-8099}"
export RVA_DEVICE="${RVA_DEVICE:-}"          # auto: cuda:0 if avail else cpu

# --- Person-only (permanent) + model ---
export RVA_CLASSES="person"
export RVA_MODEL="${RVA_MODEL:-models/yolo26n.pt}"
export RVA_CONF="${RVA_CONF:-0.25}"
export RVA_IMGSZ="${RVA_IMGSZ:-640}"
export RVA_TRACKER="${RVA_TRACKER:-bytetrack.yaml}"

# --- Dwell less twitchy ---
export RVA_DWELL_HYSTERESIS_S="${RVA_DWELL_HYSTERESIS_S:-1.8}"

# --- 30-min ReID memory (heuristic HSV hist) ---
export RVA_REID=1
export RVA_REID_TTL_S="${RVA_REID_TTL_S:-1800}"  # 1800s = 30 min; use 900 for 15 min
# export RVA_REID_MODEL=""  # uncomment when you have a real OSNet model

# --- Infra ---
export RVA_TZ_OFFSET_H="${RVA_TZ_OFFSET_H:-9}"
export REQUESTS_CA_BUNDLE="${REQUESTS_CA_BUNDLE:-/etc/ssl/certs/ca-certificates.crt}"

echo "[run_30keep] source=$RVA_SOURCE port=$RVA_PORT reid_ttl=${RVA_REID_TTL_S}s (30-min keep) classes=$RVA_CLASSES hysteresis=${RVA_DWELL_HYSTERESIS_S}s"
echo "[run_30keep] person-only, dwell 1.8s hysteresis, ReID threshold 0.78 (heuristic)"
echo "[run_30keep] http://127.0.0.1:${RVA_PORT}/  |  /admin  |  /monitor"
exec .venv/bin/python -m app.webapp
