#!/usr/bin/env bash
# Platform-aware dependency installer for retail-video-analysis.
# macOS (arm64): uses requirements.txt (resolves to the MPS-enabled torch wheel).
# Jetson (L4T/CUDA): uses requirements-jetson.txt for the cu132 torch wheel.
set -euo pipefail

cd "$(dirname "$0")"

PY="${PYTHON:-}"
if [[ -z "$PY" ]]; then
  for cand in python3.12 python3.13 python3.11 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
      PY="$cand"; break
    fi
  done
fi
"$PY" -m venv .venv
# Ensure pip is available (some venv creators, e.g. `uv venv`, skip it)
.venv/bin/python -m ensurepip --upgrade >/dev/null 2>&1 || true
.venv/bin/python -m pip install -U pip

is_jetson=0
if [[ -f /etc/nv_tegra_release ]]; then
  is_jetson=1
elif [[ "$(uname -m)" == "aarch64" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  is_jetson=1
fi

if [[ "$is_jetson" == "1" ]]; then
  echo "Detected Jetson: installing CUDA 13.2 torch"
  .venv/bin/python -m pip install -r requirements-jetson.txt
else
  echo "Detected non-Jetson ($(uname -s) $(uname -m)): installing default requirements"
  .venv/bin/python -m pip install -r requirements.txt
fi

echo "Done. Next: cp .env.example .env  (edit as needed), then:"
echo "  RVA_SOURCE=demo .venv/bin/python -m app.webapp"
