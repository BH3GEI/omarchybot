#!/bin/sh
# development runs on TRAINING seeds only (60000+ random error, 61000+ domain-randomised sd 0.09)
cd "$(dirname "$0")/../.."
P=sim/.venv/bin/python; POL=phase3/weights/approach_policy_ap2.npy
$P phase3/followup2/eval3.py --policy $POL --servo-abort --seeds 60000-60023 --error random --tag fu2dev_D_random --kw '{"measure_turn":true,"range_regrasp":true,"lag_comp":true,"overcmd":15,"regrasp_frac":0.65,"max_near_shift":0.02}' > phase3/out/fu2/dev_D_random.log 2>&1
$P phase3/followup2/eval3.py --policy $POL --servo-abort --seeds 61000-61023 --error random --error-sd 0.09 --tag fu2dev_D_sd09 --kw '{"measure_turn":true,"range_regrasp":true,"lag_comp":true,"overcmd":15,"regrasp_frac":0.65,"max_near_shift":0.02}' > phase3/out/fu2/dev_D_sd09.log 2>&1
$P phase3/followup2/eval3.py --policy $POL --servo-abort --seeds 61000-61023 --error random --error-sd 0.09 --tag fu2dev_ref_sd09 --kw '{"pitch_cap":false,"new_verify":false}' > phase3/out/fu2/dev_ref_sd09.log 2>&1
