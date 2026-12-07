#!/bin/bash
# friction-cap sweep (twin-hard STATUS): retry path, privileged teacher grasp (DORA_SKILL=teacher), no joint error,
# valve frictionloss fixed per run. Run from the worktree root on a compute host: bash evalsuite/cap_sweep.sh OUTROOT N
O=${1:-evalsuite/out/cap};N=${2:-8};mkdir -p $O
export DORA_SKILL=teacher SUITE_FRIC_MAX=${SUITE_FRIC_MAX:-1.0}
[ -n "$TS" ] || $SUITE_PY suite.py run --tasks valve_turn --paths retry --split train --n $N --jobs 4 --error none --out $O/f0.08
for t in ${TS:-0.15 0.25 0.35 0.5 0.7 1.0}; do
  u=$(python3 -c "print(($t-0.08)/($SUITE_FRIC_MAX-0.08))")
  $SUITE_PY suite.py run --tasks valve_turn --paths retry --split train --n $N --jobs 4 --error none --hard 1 --axes friction --hard-set friction=$u --out $O/f$t
done
echo SWEEP_DONE
