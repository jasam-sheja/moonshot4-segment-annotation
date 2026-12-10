#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${CONFIRM_PYTHON:-}" ]]; then
    PY="$CONFIRM_PYTHON"
elif [[ -x "$HERE/.venv/bin/python" ]]; then
    PY="$HERE/.venv/bin/python"
elif [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]]; then
    PY="$CONDA_PREFIX/bin/python"
elif [[ -x /home/alsherfawi/miniforge3/envs/GVS/bin/python ]]; then
    PY=/home/alsherfawi/miniforge3/envs/GVS/bin/python
else
    PY=python3
fi
exec "$PY" "$HERE/confirm_tool.py" "$@"
