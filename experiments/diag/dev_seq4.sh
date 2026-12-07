#!/bin/bash
PATHS=memory,retry N=80 JOBS=4 diag/dev.sh mr80fwd DORA_GRIP=fwd DORA_TURN_REGRASP=12
PATHS=memory,retry N=80 JOBS=4 diag/dev.sh mr80en DORA_GRIP=fwd,enough DORA_TURN_REGRASP=12
echo alldone > diag/out/dev_seq4.done
