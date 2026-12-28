#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export PYTHONUTF8=1

if [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
    KENNY_PYTHON="$SCRIPT_DIR/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    KENNY_PYTHON="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
    KENNY_PYTHON="$(command -v python)"
else
    echo "[ERROR] Python 3 interpreter not found. Install python3 or create .venv in $SCRIPT_DIR." >&2
    exit 1
fi

echo "Starting Kenny AI Agent Environment ($KENNY_PYTHON)..."
exec "$KENNY_PYTHON" "$SCRIPT_DIR/run.py" "$@"
