#!/usr/bin/env bash
set -euo pipefail
script_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mujoco4_python="${DEMO2SKILL_MUJOCO4_PYTHON:-${EGO2SKILL_MUJOCO4_PYTHON:-python3}}"
export PYTHONPATH="$script_root/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$mujoco4_python" "$@"
