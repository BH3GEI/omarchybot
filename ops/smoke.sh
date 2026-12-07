#!/usr/bin/env bash
# ops/smoke.sh   quick check after ops/setup.sh: imports, unit tests, one twin episode per path on one held-out seed.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$PWD/.venv/bin/python}
export PY SUITE_PY=$PY AISLE_SRC=${AISLE_SRC:-$PWD/third_party/aisle/src}
[ "$(uname)" = Linux ] && export MUJOCO_GL=${MUJOCO_GL:-egl}   # headless Linux; macOS uses its default backend
cd core
"$PY" - <<'PY'
import sys;sys.path[:0]=['.','harness','../sim']
import mujoco,kin,twin,router,skills,executor,env  # noqa
from evalsuite import tasks,paths
print('imports ok: mujoco',mujoco.__version__,'| tasks',len(tasks.TASKS),'| paths',len(paths.PATHS))
PY
fail=0
for t in tests/test_*.py; do
  if "$PY" "$t" > "/tmp/omarchybot-smoke-$(basename "$t").log" 2>&1; then echo "pass $t"; else echo "FAIL $t (log /tmp/omarchybot-smoke-$(basename "$t").log)"; fail=1; fi
done
[ $fail = 0 ] || { echo "unit tests failed"; exit 1; }
out=evalsuite/out/smoke-$(date +%Y%m%d-%H%M%S)
"$PY" suite.py run --tasks valve_turn --paths memory,retry --n 1 --hard 0.6 --jobs 2 --out "$out"
if grep -q '"failure": "crash"' "$out/rows.jsonl"; then echo "episode crashed: see $out/logs"; exit 1; fi
echo "smoke ok"
