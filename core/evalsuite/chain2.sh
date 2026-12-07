#!/bin/bash
# combined level calibration on train seeds 0-19: memory + retry at the levels given
cd ~/dora/wt/hard
[ -n "$NOWAIT" ] || until grep -q CHAIN1_DONE evalsuite/out/comb/chain1.log; do sleep 30; done
for L in ${LEVELS:-0.6}; do
  $SUITE_PY suite.py run --tasks valve_turn --paths memory,retry --split train --n 20 --jobs 4 --hard $L --out evalsuite/out/comb/L$L
done
echo CHAIN2_DONE
