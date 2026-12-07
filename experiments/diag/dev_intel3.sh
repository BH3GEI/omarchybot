#!/bin/bash
PATHS=retry N=80 diag/dev.sh ir80fwd DORA_GRIP=fwd DORA_TURN_REGRASP=12 & PATHS=retry N=80 diag/dev.sh ir80vt DORA_GRIP=fwd,vtrack DORA_TURN_REGRASP=12 & wait
echo alldone > diag/out/dev_intel3.done
