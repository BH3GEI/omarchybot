#!/bin/bash
# Record the episodes behind the operator's 几何穿透 contact sheets (clipchk/*.jpg) with DORA_TRACE, 3 at a time (the compute host budget).
# valve 1014 with the integ4 settings (DORA_GRIP=off DORA_TURN_REGRASP=6), gen tasks with the code defaults (= gen_c1).
# Run on the compute host via drun, under nohup:  nohup bash viz/tools/cliprun.sh viz/out/clip > viz/out/clip.log 2>&1 &
o=${1:-viz/out/clip};mkdir -p $o
DORA_GRIP=off DORA_TURN_REGRASP=6 bash viz/tools/rerun.sh $o 1 retry:1014 && \
bash viz/tools/rerun.sh $o 1 button_press/retry:1002 drawer_pull/retry:1002 cup_push/retry:1004 && \
bash viz/tools/rerun.sh $o 1 stack_blocks/retry:1000 door_push/retry:1004
echo ALLDONE
