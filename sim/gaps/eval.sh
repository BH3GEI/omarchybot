#!/bin/bash
# eval.sh TAG [SEEDS] : run on a mini through drun. Snapshots this tree to sim/out/gaps/src_TAG and starts, detached,
# harness valve seeds SEEDS (default 8-15, error random) from the frozen memory (memory.json/variants.json here).
# Log sim/out/gaps/ev_TAG.log, pid ev_TAG.pid. Workers per run: W (default 2). Uses the remote $PY.
T=$(cd "$(dirname "$0")/../.." && pwd); G=$T/sim/out/gaps; D=$G/src_$1; E=$G/ev_$1
mkdir -p $D $E && rsync -a --delete --exclude sim/out --exclude harness/out --exclude data --exclude evidence --exclude sim/simready_raw --exclude __pycache__ $T/ $D/
for l in data evidence sim/simready_raw; do ln -sfn "$(readlink -f $T/$l)" $D/$l; done
cp $T/sim/gaps/memory.json $T/sim/gaps/variants.json $E/
cd $D || exit 1
DORA_WM_WORKERS=${W:-2} nohup $PY harness/run.py --tasks valve --seeds ${2:-8-15} --error random --memory $E/memory.json --tag $1 > $G/ev_$1.log 2>&1 < /dev/null &
echo $! > $G/ev_$1.pid; echo started $1 pid $(cat $G/ev_$1.pid)
