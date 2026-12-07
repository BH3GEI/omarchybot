#!/bin/sh
# Follow-up 2 held-out evals (configuration frozen after the dev runs on training seeds 60000+/61000+)
cd "$(dirname "$0")/../.."
P=sim/.venv/bin/python; POL=phase3/weights/approach_policy_ap2.npy
D='{"measure_turn":true,"range_regrasp":true,"lag_comp":true,"overcmd":15,"regrasp_frac":0.65,"max_near_shift":0.02}'
V='{"new_verify":true}'
$P phase3/followup2/eval3.py --policy $POL --servo-abort --seeds 8-27 --error fitted --tag fu2_D_fitted --kw "$D" > phase3/out/fu2/fu2_D_fitted.log 2>&1
$P phase3/followup2/eval3.py --policy $POL --servo-abort --seeds 8-47 --error random --tag fu2_D_random --kw "$D" > phase3/out/fu2/fu2_D_random.log 2>&1
$P phase3/followup2/eval3.py --policy $POL --servo-abort --seeds 8-27 --error fitted --tag fu2_V_fitted --kw "$V" > phase3/out/fu2/fu2_V_fitted.log 2>&1
$P phase3/followup2/eval3.py --policy $POL --servo-abort --seeds 8-47 --error random --tag fu2_V_random --kw "$V" > phase3/out/fu2/fu2_V_random.log 2>&1
