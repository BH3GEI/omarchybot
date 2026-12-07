#!/bin/bash
# twin-clip ablation: one DORA_TWIN_COLL fix at a time on the generated tasks the combined run moved (n=20, memory+retry, as clip_eval.sh gen)
O=evalsuite/out
run(){ c=$1;t=$2;DORA_TWIN_COLL=$c SUITE_GEN=1 DORA_WM_CRITIC=off $SUITE_PY suite.py run --tasks $t --paths memory,retry --split heldout --n 20 --hard 0.6 --jobs 3 --out $O/clipabl-$c > $O/clipabl-$c.log 2>&1;echo done $c $(date); }
run cam door_push,button_press,cup_push,drawer_pull,stack_blocks &
run chassis door_push,button_press,cup_push,drawer_pull,stack_blocks &
wait
run cup cup_push
echo ALLDONE $(date)
