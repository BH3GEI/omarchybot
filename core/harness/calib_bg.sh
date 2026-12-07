#!/bin/bash
# remote helper (run through drun): snapshot this synced worktree as ../wmfit_runs/<tag> and run calibrate there in the
# background; results land in ~/dora/wt/wmfit/harness/out/<tag>.{jsonl,log} so the next drun pulls them back.
#   drun.sh a compute host . 'bash harness/calib_bg.sh TAG SEEDS [WORKERS]'
tag=$1;seeds=$2;w=${3:-4};here=$PWD;snap=$HOME/dora/wt/wmfit_runs/$tag
mkdir -p $snap harness/out && rsync -a --delete --exclude out/ ./ $snap/ && cd $snap
rm -f $here/harness/out/$tag.jsonl
DORA_WM_WORKERS=$w nohup $PY harness/calibrate.py --seeds $seeds --out $here/harness/out/$tag.jsonl > $here/harness/out/$tag.log 2>&1 &
echo "started $tag pid $! in $snap"
