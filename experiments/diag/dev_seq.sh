#!/bin/bash
# dev_seq.sh: dev conditions one after another on the compute host (memory path, 40 train seeds, jobs 4)
for c in "base DORA_GRIP=" "alt DORA_GRIP=alt" "fwd DORA_GRIP=fwd" "altfwd DORA_GRIP=alt,fwd" "rg12 DORA_TURN_REGRASP=12" "push DORA_GRIP=push" "sq300 DORA_GRIP_SQUEEZE=300"; do
  set -- $c; JOBS=4 diag/dev.sh "$@"
done
echo alldone > diag/out/dev_seq.done
