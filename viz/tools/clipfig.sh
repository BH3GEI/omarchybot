#!/bin/bash
# re-render the overlay figures at the chosen moments (scan strided, summaries of the full scan are in viz/out/clipdiag)
T=viz/out/clip/trace;O=viz/out/clipfig;mkdir -p $O
f(){ $PY viz/tools/clipdiag.py $T/$1 $O/$1 --t $2 --auto 0 --stride 10 > $O/$1.log 2>&1; }
f button_press-retry-1002 79.5,83.1,87.8 & f cup_push-retry-1004 43.7,137.7,206.7 & f valve_turn-retry-1014 81.2,184.0,216.0 & wait
f stack_blocks-retry-1000 40.6,73.5,92.7 & f drawer_pull-retry-1002 72.8,130.9,154.9 & f door_push-retry-1004 27.3,36.2 & wait
echo ALLDONE
