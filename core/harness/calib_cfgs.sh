#!/bin/bash
# remote helper (through drun): imagination-only calibrate for several world-model configs, one after another, in a
# snapshot of this worktree, reusing the twin results of REAL (jsonl). Output: harness/out/<tag>.{jsonl,log}
#   drun.sh a compute host . 'bash harness/calib_cfgs.sh SNAP SEEDS REAL WORKERS "tag1:ENV=1 ENV2=0" "tag2:..."'
# WAIT_PID=n: start after that process exits; TP=0: skip the --true-particle diagnostic rollout (a quarter of the cost)
snap=$1;seeds=$2;real=$3;w=$4;shift 4;here=$PWD;sd=$HOME/dora/wt/wmfit_runs/$snap
mkdir -p $sd harness/out && rsync -a --delete --exclude out/ ./ $sd/
cat > $here/harness/out/$snap.sh <<EOS
while [ -n "$WAIT_PID" ] && kill -0 $WAIT_PID 2>/dev/null; do sleep 30; done
cd $sd
for c in $(printf '"%s" ' "$@"); do
  tag=\${c%%:*}; envs=\${c#*:}; rm -f $here/harness/out/\$tag.jsonl
  env \$envs DORA_WM_WORKERS=$w $PY harness/calibrate.py --seeds $seeds \$( [ "$real" = - ] || echo --real-from $here/$real ) $( [ "${TP:-1}" = 0 ] || echo --true-particle ) --out $here/harness/out/\$tag.jsonl > $here/harness/out/\$tag.log 2>&1
  $PY harness/calib_report.py $here/harness/out/\$tag.jsonl > $here/harness/out/\$tag.report 2>&1
done
EOS
nohup bash $here/harness/out/$snap.sh > $here/harness/out/$snap.runlog 2>&1 &
echo "started $snap pid $!"
