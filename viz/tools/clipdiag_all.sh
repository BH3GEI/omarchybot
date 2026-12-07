#!/bin/bash
# clipdiag on the six recorded episodes (viz/out/clip/trace), matched to the operator's contact sheets in ~/dora/clipchk; 3 at a time.
T=viz/out/clip/trace;G=~/dora/clipchk;O=viz/out/clipdiag
run(){ $PY viz/tools/clipdiag.py $T/$1 $O/$1 --grid $G/$2.jpg --tiles $3 --auto 2 --stride ${4:-1} > $O/$1.log 2>&1; }
mkdir -p $O
run valve_turn-retry-1014 integ4-retry-1014 9,11,13 & run button_press-retry-1002 button_press-retry-1002 9,10 & run drawer_pull-retry-1002 drawer_pull-retry-1002 10,11,15 & wait
run cup_push-retry-1004 cup_push-retry-1004 2,4,8,12 & run stack_blocks-retry-1000 stack_blocks-retry-1000 11,14 & run door_push-retry-1004 door_push-retry-1004 9,13 & wait
echo ALLDONE
