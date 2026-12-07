#!/bin/bash
# runs the dev conditions two at a time (a compute host: 8 cores, 3 jobs each)
diag/dev.sh base DORA_GRIP= & diag/dev.sh sq300 DORA_GRIP_SQUEEZE=300 & wait
diag/dev.sh push DORA_GRIP=push & diag/dev.sh rg12 DORA_TURN_REGRASP=12 & wait
echo alldone > diag/out/dev_all.done
