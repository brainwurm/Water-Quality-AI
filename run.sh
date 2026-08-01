#!/usr/bin/env bash
#
# Start the whole stack with one command:
#
#     ./run.sh
#
# Brings up the FastAPI service on :8000 and the Vite UI on :5173, waits until
# the model is actually loaded, and shuts both down cleanly on Ctrl-C.
#
#     ./run.sh --api-only     service only, no UI
#     ./run.sh --no-open      don't open the browser
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP="$ROOT/microorganism-classifier"
LOGS="${WQAI_LOG_DIR:-/Users/Shared/microorganism-logs}"
API_PORT=8000
UI_PORT=5173

API_ONLY=0
OPEN_BROWSER=1
for arg in "$@"; do
  case "$arg" in
    --api-only) API_ONLY=1 ;;
    --no-open)  OPEN_BROWSER=0 ;;
    -h|--help)  sed -n '3,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

say()  { printf '\033[1;36m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m!!\033[0m  %s\n' "$*"; }
die()  { printf '\033[1;31mxx\033[0m  %s\n' "$*" >&2; exit 1; }

mkdir -p "$LOGS"
cd "$APP"

# --- interpreter -------------------------------------------------------------
# The venv lives outside the project on purpose: this tree is under iCloud,
# which evicts file contents and leaves placeholders that stall imports for
# minutes. Prefer the shared venv, fall back to a local one.
for candidate in \
  "/Users/Shared/microorganism-venv/bin/python" \
  "$APP/.venv/bin/python" \
  "$(command -v python3 || true)"
do
  if [ -x "$candidate" ]; then PY="$candidate"; break; fi
done
[ -n "${PY:-}" ] || die "no python interpreter found"

"$PY" -c "import fastapi, onnxruntime" 2>/dev/null \
  || die "dependencies missing in $PY — run: $PY -m pip install -r requirements.txt"

# --- model present? ----------------------------------------------------------
[ -f checkpoints/onnx/model_int8.onnx ] || [ -f checkpoints/onnx/model_fp32.onnx ] \
  || die "no ONNX model in checkpoints/onnx — run: $PY scripts/quantize.py"

# --- stop anything we started earlier ----------------------------------------
# Matched narrowly so this only ever kills this project's own processes.
pkill -f "uvicorn server.app:app" 2>/dev/null && say "stopped a previous API" || true
pkill -f "$APP/web/node_modules/.bin/vite" 2>/dev/null && say "stopped a previous UI" || true
sleep 1

PIDS=()
cleanup() {
  echo
  say "shutting down"
  for pid in "${PIDS[@]:-}"; do kill "$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# --- API ---------------------------------------------------------------------
say "starting API on :$API_PORT"
PYTHONUNBUFFERED=1 "$PY" -m uvicorn server.app:app \
  --host 127.0.0.1 --port "$API_PORT" > "$LOGS/api.log" 2>&1 &
PIDS+=($!)

for i in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:$API_PORT/health" >/dev/null 2>&1; then break; fi
  kill -0 "${PIDS[0]}" 2>/dev/null || { tail -20 "$LOGS/api.log"; die "API died on startup"; }
  [ "$i" = 60 ] && { tail -20 "$LOGS/api.log"; die "API did not become healthy in 60s"; }
  sleep 1
done

READY=$(curl -s "http://127.0.0.1:$API_PORT/health" \
  | "$PY" -c 'import json,sys; h=json.load(sys.stdin); print("%s  %s  T=%.4f  %s" % (
      "ready" if h["ready"] else "NOT READY", h["model"], h["temperature"], h["provider"]))' 2>/dev/null || echo "?")
say "API $READY"

if [ "$API_ONLY" = 1 ]; then
  say "API only. http://127.0.0.1:$API_PORT/health   (Ctrl-C to stop)"
  wait "${PIDS[0]}"
  exit 0
fi

# --- UI ----------------------------------------------------------------------
command -v npm >/dev/null || die "npm not found — install Node 20+"
cd "$APP/web"

# iCloud turns node_modules into placeholder stubs. Vite then takes ~40s to boot
# and hangs serving the page, with nothing in its output naming the cause.
# Reinstalling is seconds; materialising the placeholders takes many minutes.
if [ ! -d node_modules ]; then
  say "installing web dependencies"
  npm install --no-audit --no-fund
else
  STUBS=$(find node_modules -type f -print0 2>/dev/null \
    | xargs -0 ls -lO 2>/dev/null | grep -c dataless || true)
  if [ "${STUBS:-0}" -gt 50 ]; then
    warn "$STUBS node_modules files are iCloud placeholders — reinstalling (fast)"
    rm -rf node_modules && npm install --no-audit --no-fund
  fi
fi

say "starting UI on :$UI_PORT"
npm run dev > "$LOGS/vite.log" 2>&1 &
PIDS+=($!)

for i in $(seq 1 60); do
  curl -sf -o /dev/null "http://localhost:$UI_PORT/" && break
  kill -0 "${PIDS[1]}" 2>/dev/null || { tail -20 "$LOGS/vite.log"; die "UI died on startup"; }
  [ "$i" = 60 ] && { tail -20 "$LOGS/vite.log"; die "UI did not come up in 60s"; }
  sleep 1
done

echo
say "UI   http://localhost:$UI_PORT"
say "API  http://127.0.0.1:$API_PORT/health"
say "logs $LOGS/{api,vite}.log"
echo "    Ctrl-C to stop both."
echo

[ "$OPEN_BROWSER" = 1 ] && command -v open >/dev/null && open "http://localhost:$UI_PORT" || true

wait
