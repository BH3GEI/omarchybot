#!/bin/sh
# development runs on TRAINING seeds only (62000+ sd 0.06, 63000+ sd 0.04), with diagnostic traces
cd "$(dirname "$0")/../.."
P=sim/.venv/bin/python;X=phase3/followup3/diag_first.py
D='"measure_turn":true,"range_regrasp":true,"lag_comp":true,"overcmd":15,"regrasp_frac":0.65,"max_near_shift":0.02'
for s in 06 04; do
  seeds=$([ $s = 06 ] && echo 62000-62047 || echo 63000-63047)
  $P $X --episode episode4 --seeds $seeds --error-sd 0.$s --tag dev_E_sd$s --kw "{$D,\"tilt_max\":0.6,\"retract\":true,\"fast_range\":true}" > phase3/out/fu3/dev_E_sd$s.log 2>&1
done
$P $X --episode episode4 --seeds 63000-63047 --error-sd 0.04 --tag dev_F_sd04 --kw "{$D,\"fast_range\":true}" > phase3/out/fu3/dev_F_sd04.log 2>&1
for s in 06 04; do
  seeds=$([ $s = 06 ] && echo 62000-62047 || echo 63000-63047)
  $P $X --episode episode4 --seeds $seeds --error-sd 0.$s --tag dev_R_sd$s --kw "{$D,\"retract\":true,\"fast_range\":true}" > phase3/out/fu3/dev_R_sd$s.log 2>&1
done
