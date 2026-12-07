#!/bin/bash
# round 3 recordings + renders (on the compute host via drun):  viz/tools/record_r3.sh OUT
O=$1
bash viz/tools/rerun.sh $O 1 door_push/retry:1004 door_push/memory:1000 cup_push/retry:1004 cup_push/memory:1001 drawer_pull/retry:1002 button_press/retry:1002
bash viz/tools/rerun.sh $O 1 button_press/retry:1003 stack_blocks/retry:1006 stack_blocks/retry:1000 retry:1014 memory:1001
#rerun2 (critic off for gen tasks): viz/tools/rerun.sh OUT 1 door_push/retry:1004 cup_push/retry:1004 drawer_pull/retry:1002 button_press/retry:1002 button_press/retry:1003 stack_blocks/retry:1006 stack_blocks/retry:1000
ls $O/trace
for d in $O/trace/*/;do ( $PY viz/tools/render.py $d $d/video.mp4 > $d/render.log 2>&1; echo rendered $d $? ) & done; wait
rm -f $O/trace/*/model.mjb $O/trace/*/qpos.npz
du -sh $O
