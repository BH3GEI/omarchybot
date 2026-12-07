#!/bin/sh
# ablation: no learned head, old global logits (side > oblique > steep) + the fallback rule
cd "$(dirname "$0")/../.."
P=sim/.venv/bin/python
$P phase3/followup/eval2.py --policy phase3/followup/policy_init_fallback.npy --seeds 8-27 --error fitted --tag fu_init_fallback_fitted
$P phase3/followup/eval2.py --policy phase3/followup/policy_init_fallback.npy --seeds 8-47 --error random --tag fu_init_fallback_random
