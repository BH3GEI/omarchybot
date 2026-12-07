#!/bin/bash
for c in "fwdrg12 DORA_GRIP=fwd DORA_TURN_REGRASP=12" "fwdrg9 DORA_GRIP=fwd DORA_TURN_REGRASP=9"; do
  set -- $c; JOBS=4 diag/dev.sh "$@"
done
