#!/bin/bash
# conf.sh: after v2std-grip. (a) off-switch identity on final code, (b) confirmation 1080-1159 memory+retry off/on
# (suite resume: rows.jsonl pre-filled with the 1000-1079 rows, --n 160 runs only 1080-1159), (c) redrop on 1000-1079.
S="--tasks valve_turn --split heldout --hard 0.6 --jobs 4"
$SUITE_PY suite.py run $S --paths memory,retry --n 8 --out diag/out/ident_off2 > diag/out/ident_off2.log 2>&1
mkdir -p evalsuite/out/conf-off evalsuite/out/conf-grip
cp diag/seedrows/integ4_mr.jsonl evalsuite/out/conf-off/rows.jsonl
cp diag/seedrows/grip_mr.jsonl evalsuite/out/conf-grip/rows.jsonl
$SUITE_PY suite.py run $S --paths memory,retry --n 160 --out evalsuite/out/conf-off > evalsuite/out/conf-off.log 2>&1
DORA_GRIP=fwd DORA_TURN_REGRASP=12 $SUITE_PY suite.py run $S --paths memory,retry --n 160 --out evalsuite/out/conf-grip > evalsuite/out/conf-grip.log 2>&1
DORA_GRIP=fwd,redrop DORA_TURN_REGRASP=12 $SUITE_PY suite.py run $S --paths memory,retry --n 80 --out evalsuite/out/v2std-grip-rd > evalsuite/out/v2std-grip-rd.log 2>&1
echo alldone > evalsuite/out/conf.done
