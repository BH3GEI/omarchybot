#!/bin/sh
cd "$(dirname "$0")/../.."
P=sim/.venv/bin/python
$P phase3/followup/eval2.py --policy phase3/weights/approach_policy_ap2.npy --seeds 8-27 --error fitted --tag fu_ap2_fitted
$P phase3/followup/eval2.py --policy phase3/weights/approach_policy_ap2.npy --seeds 8-47 --error random --tag fu_ap2_random
