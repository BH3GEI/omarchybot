#!/bin/bash
# cmp_rt.sh: run_twin.sh + a small sweep with $PY (set by drun; MJ=401 for 4.0.1). Output in sim/out/rt_<mujoco version>
cd "$(dirname "$0")/.." || exit 1
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost   # macOS urllib would send loopback via the system proxy
V=$($PY -c "import mujoco;print(mujoco.__version__)")
H=$PWD/sim/out/rt_$V; rm -rf "$H"; mkdir -p "$H/dora-loop"
s=$(date +%s)
PY=$PY HOME_T=$H COOLDOWN=2 sim/run_twin.sh --error random --seed 3 > $H.log 2>&1 &
R=$!
$PY sim/sweep.py $H DESC=0.030,0.040 6 > $H.sweep.log 2>&1
wait $R
echo "mujoco $V wall $(( $(date +%s)-s ))s" | tee -a $H.sweep.log
