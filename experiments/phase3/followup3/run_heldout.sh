#!/bin/sh
# HELD-OUT, run once with the frozen config (followup3/config_final.json)
cd "$(dirname "$0")/../.."
P=sim/.venv/bin/python; POL=phase3/weights/approach_policy_ap2.npy
KW=$($P -c "import json;print(json.dumps(json.load(open('phase3/followup3/config_final.json'))['kw']))")
$P phase3/followup3/eval4.py --policy $POL --servo-abort --seeds 8-47 --error random --tag fu3_GC_random --kw "$KW" > phase3/out/fu3/fu3_GC_random.log 2>&1
$P phase3/followup3/eval4.py --policy $POL --servo-abort --seeds 8-27 --error fitted --tag fu3_GC_fitted --kw "$KW" > phase3/out/fu3/fu3_GC_fitted.log 2>&1
