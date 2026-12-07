#!/bin/bash
# twin-clip: the recommended default (DORA_TWIN_COLL=chassis) on the standard valve evaluation, vs grip_results/v2std-grip-en
# (memory, retry) and evalsuite/out/clipwm-off (wm). the compute host, --hard 0.6, heldout 1000-1079.
O=evalsuite/out
DORA_TWIN_COLL=chassis $SUITE_PY suite.py run --tasks valve_turn --paths memory,retry --split heldout --n 80 --hard 0.6 --jobs 3 --out $O/clipch-mr > $O/clipch-mr.log 2>&1 &
DORA_TWIN_COLL=chassis DORA_WM_WORKERS=2 $SUITE_PY suite.py run --tasks valve_turn --paths wm --split heldout --n 80 --hard 0.6 --jobs 3 --out $O/clipch-wm > $O/clipch-wm.log 2>&1 &
wait;echo ALLDONE $(date)
