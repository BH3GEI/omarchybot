#!/bin/bash
# twin-push evaluation runner (run inside a drun copy, under nohup).
#   bash pushx/ev.sh TAG STAGE N [SPLIT]   env in front: DORA_TWIN_COLL, DORA_PUSH, DORA_WATCHER ...
#   STAGE: gen = 5 generated tasks memory,retry   push = door/cup/button memory,retry   mr = valve memory,retry   wm = valve wm
#          wv = valve memory,retry (for the watcher regression)
mkdir -p evalsuite/out;T=$1;S=$2;N=${3:-20};SP=${4:-heldout};O=evalsuite/out;export DORA_PEN=1
echo "start $T $S n=$N split=$SP $(date) mujoco=$($SUITE_PY -c 'import mujoco;print(mujoco.__version__)') COLL=${DORA_TWIN_COLL:-default} PUSH=${DORA_PUSH:-new} WATCHER=${DORA_WATCHER:-off}"
case $S in
 mr)   $SUITE_PY suite.py run --tasks valve_turn --paths memory,retry --split $SP --n $N --hard 0.6 --jobs ${JOBS:-3} --out $O/$T-mr;;
 wm)   DORA_WM_WORKERS=${WMW:-1} $SUITE_PY suite.py run --tasks valve_turn --paths wm --split $SP --n $N --hard 0.6 --jobs ${JOBS:-3} --out $O/$T-wm;;
 gen)  SUITE_GEN=1 DORA_WM_CRITIC=off $SUITE_PY suite.py run --tasks drawer_pull,door_push,cup_push,button_press,stack_blocks --paths memory,retry --split $SP --n $N --hard 0.6 --jobs ${JOBS:-3} --out $O/$T-gen;;
 push) SUITE_GEN=1 DORA_WM_CRITIC=off $SUITE_PY suite.py run --tasks door_push,cup_push,button_press --paths memory,retry --split $SP --n $N --hard 0.6 --jobs ${JOBS:-3} --out $O/$T-push;;
esac
echo "DONE $T $S $(date)"
