#!/usr/bin/env bash
#
# Runs the full distributed video-captioning system on a single machine, for
# local testing/demos without a Jetson Nano: starts the laptop inference
# server (BLIP-2) and the Nano-side app (camera + web UI) as two processes
# on this machine, using this machine's own GPU and webcam.
#
# Usage:
#   ./run_local_demo.sh
#
# Requires a venv at .venv/ with both requirements.txt and laptop/requirements.txt
# installed (see README.md "Deployment"). Press Ctrl+C to stop both processes.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_PY="$SCRIPT_DIR/.venv/bin/python"
if [[ ! -x "$VENV_PY" ]]; then
    echo "Error: $SCRIPT_DIR/.venv not found." >&2
    echo "Set it up first — see README.md 'Deployment', or:" >&2
    echo "  python3.12 -m venv .venv && source .venv/bin/activate" >&2
    echo "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121" >&2
    echo "  pip install -r requirements.txt -r laptop/requirements.txt" >&2
    exit 1
fi

SERVER_PORT=5001
APP_PORT=5000
SERVER_URL="http://localhost:${SERVER_PORT}"

echo "[demo] starting laptop inference server (BLIP-2) on :${SERVER_PORT} ..."
( cd "$SCRIPT_DIR/laptop" && exec "$VENV_PY" server.py ) &
SERVER_PID=$!

cleanup() {
    echo ""
    echo "[demo] stopping laptop server (pid $SERVER_PID) ..."
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[demo] waiting for inference server to become healthy (first run downloads ~10GB of weights) ..."
until curl -sf "${SERVER_URL}/health" > /dev/null 2>&1; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "Error: laptop server exited before becoming healthy — check the output above." >&2
        exit 1
    fi
    sleep 2
done
echo "[demo] laptop server ready."

echo "[demo] starting Nano-side app on :${APP_PORT}, using this machine's camera ..."
echo "[demo] once ready, open http://localhost:${APP_PORT} in your browser."
( cd "$SCRIPT_DIR/src" && exec "$VENV_PY" main.py --server-url "$SERVER_URL" )
