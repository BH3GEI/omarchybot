#!/bin/bash
# round 3, gen-task retry episodes with the critic off (parity with gen_c1):  viz/tools/record_r3b.sh OUT
O=$1
bash viz/tools/rerun.sh $O 1 door_push/retry:1004 cup_push/retry:1004 drawer_pull/retry:1002 button_press/retry:1002 button_press/retry:1003 stack_blocks/retry:1006 stack_blocks/retry:1000
for d in $O/trace/*/;do ( $PY viz/tools/render.py $d $d/video.mp4 > $d/render.log 2>&1; echo rendered $d $? ) & done; wait
rm -f $O/trace/*/model.mjb $O/trace/*/qpos.npz
du -sh $O
