#!/bin/bash
# conf_wm.sh: wm confirmation 1080-1159 off/on (resume trick, see conf.sh)
S="--tasks valve_turn --split heldout --hard 0.6 --jobs 4"
mkdir -p evalsuite/out/confwm-off evalsuite/out/confwm-grip
cp diag/seedrows/integ4_wm.jsonl evalsuite/out/confwm-off/rows.jsonl
cp diag/seedrows/grip_wm.jsonl evalsuite/out/confwm-grip/rows.jsonl
$SUITE_PY suite.py run $S --paths wm --n 160 --out evalsuite/out/confwm-off > evalsuite/out/confwm-off.log 2>&1
DORA_GRIP=fwd DORA_TURN_REGRASP=12 $SUITE_PY suite.py run $S --paths wm --n 160 --out evalsuite/out/confwm-grip > evalsuite/out/confwm-grip.log 2>&1
echo alldone > evalsuite/out/confwm.done
