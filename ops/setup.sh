#!/usr/bin/env bash
# ops/setup.sh [mujoco-version]   one-time setup: Python venv + AISLE (kinematics library) under third_party/
# Default MuJoCo 4.0.1; pass 3.17.0 to reproduce the older standard numbers.
set -euo pipefail
cd "$(dirname "$0")/.."
MJ=${1:-4.0.1}
AISLE_REPO=${AISLE_REPO:-https://github.com/BH3GEI/AISLE.git}
AISLE_REV=${AISLE_REV:-309216db950a1c2ad666d36e31036dd0bb73b032}
# AISLE (SO-101 URDF chain, joint limits, IK) is used as a library: only src/, env/ and assets/ are needed.
# Offline: AISLE_DIR=/path/to/aisle ops/setup.sh links an existing checkout instead.
if [ -n "${AISLE_DIR:-}" ]; then
  mkdir -p third_party; ln -sfn "$(cd "$AISLE_DIR" && pwd)" third_party/aisle
elif [ ! -e third_party/aisle/src/aisle ]; then
  rm -rf third_party/aisle; mkdir -p third_party/aisle
  git -C third_party/aisle init -q
  git -C third_party/aisle remote add origin "$AISLE_REPO"
  git -C third_party/aisle sparse-checkout set src env assets
  git -C third_party/aisle fetch -q --depth 1 --filter=blob:none origin "$AISLE_REV"
  git -C third_party/aisle checkout -q FETCH_HEAD
fi
command -v uv >/dev/null || { echo "uv not found: https://docs.astral.sh/uv/" >&2; exit 1; }
[ -x .venv/bin/python ] || uv venv -q -p 3.11 .venv
uv pip install -q -p .venv/bin/python -r requirements.txt "mujoco==$MJ"
.venv/bin/python -c "import mujoco,numpy;print('mujoco',mujoco.__version__,'numpy',numpy.__version__)"
echo "ok: activate with  source .venv/bin/activate ; run from core/  (cd core)"
