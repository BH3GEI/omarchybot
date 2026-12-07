#!/bin/bash
PATHS=retry N=80 JOBS=4 diag/dev.sh ir80en DORA_GRIP=fwd,enough DORA_TURN_REGRASP=12 & PATHS=memory N=80 JOBS=3 diag/dev.sh im80en DORA_GRIP=fwd,enough DORA_TURN_REGRASP=12 & wait
PATHS=memory N=80 JOBS=4 diag/dev.sh im80fwd DORA_GRIP=fwd DORA_TURN_REGRASP=12
echo alldone > diag/out/dev_intel4.done
