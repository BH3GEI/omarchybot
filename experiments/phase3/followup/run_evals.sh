#!/bin/sh
# the four follow-up evals, sequentially, 6 workers each
cd "$(dirname "$0")/../.."
P=sim/.venv/bin/python
$P phase3/followup/eval2.py --seeds 8-47 --error random --tag fu_old_random --no-fallback
$P phase3/followup/eval2.py --seeds 8-27 --error fitted --tag fu_old_fitted --no-fallback
$P phase3/followup/eval2.py --policy phase3/weights/approach_policy_ap1.npy --seeds 8-47 --error random --tag fu_ap1_random
$P phase3/followup/eval2.py --policy phase3/weights/approach_policy_ap1.npy --seeds 8-27 --error fitted --tag fu_ap1_fitted
