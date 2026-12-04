#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
WEBDEMO="$ROOT/miku/webdemo"
PY=${PY:-/home/xbs66/.conda/envs/rvc/bin/python}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}

mkdir -p "$WEBDEMO/uploads" "$WEBDEMO/songs"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

exec "$PY" -m uvicorn app:app --app-dir "$WEBDEMO" --host "$HOST" --port "$PORT"
