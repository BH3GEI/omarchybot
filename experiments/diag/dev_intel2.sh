#!/bin/bash
diag/dev.sh ifwdrg12 DORA_GRIP=fwd DORA_TURN_REGRASP=12 & diag/dev.sh ifwdrg12rd DORA_GRIP=fwd,redrop DORA_TURN_REGRASP=12 & wait
echo alldone > diag/out/dev_intel2.done
