#!/bin/sh
# ap2 policy + fallback + servo pre-check (threshold from training episodes)
cd "$(dirname "$0")/../.."
P=sim/.venv/bin/python
$P phase3/followup/eval2.py --policy phase3/weights/approach_policy_ap2.npy --servo-abort --seeds 8-27 --error fitted --tag fu_ap2s_fitted
$P phase3/followup/eval2.py --policy phase3/weights/approach_policy_ap2.npy --servo-abort --seeds 8-47 --error random --tag fu_ap2s_random
