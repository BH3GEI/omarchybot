#!/bin/bash
# run_twin.sh [twin args...]: the newbot stack on the twin of A, end to end, on this Mac.
#   twin + dora_motion.py (in-process, fake servo bus) -> dora_grasp.py (unchanged, separate process)
# Control files live in $HOME_T/dora-loop exactly as on the robot (ALLOW_DESCEND, CONTACT_BUDGET, DESC, STOP_GRASP ...).
# Env: HOME_T (default ../sim/out/newbot), BUDGET (contact budget, default 10), PRIOR_NOISE (m, default 0.01: the real prior came from depth, ~1 cm), COOLDOWN (s, 20)
cd "$(dirname "$0")/../core" || exit 1
PY=${PY:-../sim/.venv/bin/python}
HOME_T=${HOME_T:-$PWD/../sim/out/newbot}; BUDGET=${BUDGET:-10}; COOLDOWN=${COOLDOWN:-20}; PRIOR_NOISE=${PRIOR_NOISE:-0.01}
PORT=8890
mkdir -p "$HOME_T/dora-loop"
$PY ../sim/newbot_twin.py --home "$HOME_T" "$@" > "$HOME_T/twin.log" 2>&1 &
TWIN=$!
trap 'kill $TWIN 2>/dev/null; touch "$HOME_T/dora-loop/STOP_GRASP"' EXIT
for i in $(seq 1 60); do curl -s localhost:$PORT/truth > /dev/null && break; sleep 1; done
D="$HOME_T/dora-loop"
for i in $(seq 1 60); do [ -f "$HOME_T/tmp/dora_motion_state.json" ] && break; sleep 1; done
rm -f "$D/STOP_GRASP" "$D/STOP"; touch "$D/ALLOW_DESCEND"; echo "$BUDGET" > "$D/CONTACT_BUDGET"; echo 0.030 > "$D/DESC"
# prior: like the hand-given prior on the real robot, a point on the handle 3 cm in from its near end, + noise
PRIOR=$(curl -s localhost:$PORT/truth | $PY -c "
import json,sys,numpy as np; t=json.load(sys.stdin); c=np.array(t['handle_center']); a=np.array(t['handle_axis'])
a = a if a[0] < 0 else -a                                  # toward the arm
p = c + a*(0.075-0.03); p[2] = c[2]+0.004
p[:2] += np.random.default_rng().normal(0, $PRIOR_NOISE, 2); print(','.join(f'{v:.3f}' for v in p))")
echo "prior $PRIOR" | tee -a "$HOME_T/twin.log"
HOME="$HOME_T" DORA_TMP="$HOME_T/tmp" DORA_GEOM="$HOME_T/rkin_geom_twin.json" \
  $PY tools/newbot/robot/dora_grasp.py A prior=$PRIOR cooldown=$COOLDOWN >> "$HOME_T/grasp.out" 2>&1
