#!/bin/bash
# per-axis calibration (twin-hard STATUS): each difficulty axis alone at LEVEL (default 1), memory/wm/retry, train seeds.
# bash evalsuite/axis_sweep.sh OUTROOT N "axes..." [LEVEL]   (axis 'v1' = no difficulty)
O=${1:-evalsuite/out/axes};N=${2:-16};AX=${3:-"v1 friction lever reach clutter joint camera"};LV=${4:-1};mkdir -p $O
for a in $AX; do
  if [ $a = v1 ]; then H=""; else H="--hard $LV --axes $a"; fi
  $SUITE_PY suite.py run --tasks valve_turn --paths memory,wm,retry --split train --n $N --jobs 4 $H --out $O/$a
done
echo AXES_DONE
