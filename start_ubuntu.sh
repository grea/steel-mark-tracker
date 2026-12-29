#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================================"
echo "  3-Cam Multi-Object Tracker PoC (Ubuntu/Linux Pure-CPU)"
echo "============================================================"

if [ ! -d ".venv" ]; then
  echo "[1/3] Creating virtual environment .venv ..."
  python3 -m venv .venv
fi

echo "[2/3] Installing / verifying pure-CPU dependencies ..."
.venv/bin/python -m pip install --upgrade pip >/dev/null
.venv/bin/python -m pip install -r requirements-cpu.txt

CONFIG_PATH="${1:-config/track_15m_3cam_sim.yaml}"
PORT="${2:-8080}"

echo "[3/3] Starting Web Dashboard on http://0.0.0.0:${PORT} ..."
echo "      Config: ${CONFIG_PATH}"
exec .venv/bin/python -m src.web.server --config "$CONFIG_PATH" --host 0.0.0.0 --port "$PORT"
