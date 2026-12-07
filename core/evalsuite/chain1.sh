#!/bin/bash
# after the per-axis sweep: combined level 1.0 (all axes) on train, then the v1 episode replay on the old commit
cd ~/dora/wt/hard
until grep -q AXES_DONE evalsuite/out/axes/sweep.log; do sleep 30; done
$SUITE_PY suite.py run --tasks valve_turn --paths memory,retry --split train --n 20 --jobs 4 --hard 1.0 --out evalsuite/out/comb/L1.0
cd ~/dora/wt/hardbase && $SUITE_PY suite.py run --tasks valve_turn --paths memory,wm,retry --split train --n 6 --jobs 4 --out evalsuite/out/base_v1
echo CHAIN1_DONE
