#!/bin/bash
$SUITE_PY suite.py run --tasks valve_turn --paths memory,retry --split heldout --n 8 --hard 0.6 --jobs 4 --out diag/out/ident_off > diag/out/ident_off.log 2>&1
JOBS=4 diag/dev.sh fwdrg12b DORA_GRIP=fwd DORA_TURN_REGRASP=12
PATHS=retry JOBS=4 diag/dev.sh rbase DORA_GRIP=
PATHS=retry JOBS=4 diag/dev.sh rfwdrg12 DORA_GRIP=fwd DORA_TURN_REGRASP=12
