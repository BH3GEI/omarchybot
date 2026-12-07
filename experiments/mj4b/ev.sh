#!/bin/bash
# twin-mj4b: one group of the 3.17 / 4.0.1 / speculative / COLL comparison, standard evaluation (the compute host, --hard 0.6, heldout).
#   MJ=401 drun.sh ${HOST:?set HOST to the compute host} <wt> 'nohup bash mj4b/ev.sh TAG STAGE N [SEED0] > evalsuite/out/TAG-STAGE.log 2>&1 &'
#   group env (DORA_MJ_SPEC, DORA_TWIN_COLL) is passed in front of the command; DORA_PEN=1 always (reads state only).
#   STAGE: mr = valve memory,retry   wm = valve wm   gen = 5 generated tasks memory,retry (SUITE_GEN=1, critic off, as twin-clip)
#   N = episodes per (task, path) from seed 1000; out dir evalsuite/out/TAG-STAGE (resumable)
T=$1;S=$2;N=${3:-20};O=evalsuite/out;export DORA_PEN=1
echo "start $T $S n=$N $(date) mujoco=$($SUITE_PY -c 'import mujoco;print(mujoco.__version__)') SPEC=${DORA_MJ_SPEC:-0} COLL=${DORA_TWIN_COLL:-default}"
case $S in
 mr)  $SUITE_PY suite.py run --tasks valve_turn --paths memory,retry --split heldout --n $N --hard 0.6 --jobs ${JOBS:-3} --out $O/$T-mr;;
 wm)  DORA_WM_WORKERS=${WMW:-1} $SUITE_PY suite.py run --tasks valve_turn --paths wm --split heldout --n $N --hard 0.6 --jobs ${JOBS:-3} --out $O/$T-wm;;
 gen) SUITE_GEN=1 DORA_WM_CRITIC=off $SUITE_PY suite.py run --tasks drawer_pull,door_push,cup_push,button_press,stack_blocks --paths memory,retry --split heldout --n $N --hard 0.6 --jobs ${JOBS:-3} --out $O/$T-gen;;
esac
echo "DONE $T $S $(date)"
