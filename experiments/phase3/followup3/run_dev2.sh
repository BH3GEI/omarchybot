#!/bin/sh
# development round 2, TRAINING seeds only. E2 = E re-run on the current code (must reproduce dev_E exactly);
# G = E + re-grasp re-look (40 mm); GC = G + coarse range scan; F = fast_range only (must reproduce D); R = retract only
cd "$(dirname "$0")/../.."
P=sim/.venv/bin/python;X=phase3/followup3/diag_first.py
D='"measure_turn":true,"range_regrasp":true,"lag_comp":true,"overcmd":15,"regrasp_frac":0.65,"max_near_shift":0.02'
E="$D,\"tilt_max\":0.6,\"retract\":true,\"fast_range\":true"
run(){ $P $X --episode episode4 --seeds $([ $2 = 06 ] && echo 62000-62047 || echo 63000-63047) --error-sd 0.$2 --tag dev_$1_sd$2 --kw "{$3}" > phase3/out/fu3/dev_$1_sd$2.log 2>&1; }
run E2 04 "$E"
run G 04 "$E,\"regrasp_far_mm\":40"
run G 06 "$E,\"regrasp_far_mm\":40"
run GC 04 "$D,\"tilt_max\":0.6,\"retract\":true,\"fast_range\":\"coarse\",\"regrasp_far_mm\":40"
run GC 06 "$D,\"tilt_max\":0.6,\"retract\":true,\"fast_range\":\"coarse\",\"regrasp_far_mm\":40"
run F 04 "$D,\"fast_range\":true"
run R 04 "$D,\"retract\":true"
run R 06 "$D,\"retract\":true"
