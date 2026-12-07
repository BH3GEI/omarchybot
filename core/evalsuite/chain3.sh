#!/bin/bash
# after L0.6 finishes: more combined levels on train 0-19 (memory + retry)
cd ~/dora/wt/hard
while pgrep -f "out evalsuite/out/comb/L0.6" >/dev/null; do sleep 20; done
for L in ${LEVELS:-0.75}; do
  $SUITE_PY suite.py run --tasks valve_turn --paths memory,retry --split train --n 20 --jobs 4 --hard $L --out evalsuite/out/comb/L$L
done
echo CHAIN3_DONE
