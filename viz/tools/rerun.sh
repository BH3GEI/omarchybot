#!/bin/bash
# Re-run suite episodes exactly as `suite.py run --hard 0.6 --split heldout` does (same job json -> evalsuite.worker),
# optionally recorded.  viz/tools/rerun.sh OUTDIR TRACE(0|1) [task/]path:seed ...   (on a mini, via drun; $PY set)
# task defaults to valve_turn; the five generated tasks (door_push ...) get SUITE_GEN=1 and DORA_WM_CRITIC=off (the critic model was trained on valve_turn only; integ4's default would otherwise rank their retry attempts, which changes results vs gen_c1). Switches follow the code's defaults.
# Rows -> OUTDIR/rows/<name>.json, logs -> OUTDIR/logs, traces (TRACE=1) -> OUTDIR/trace/<task>-<path>-<seed>/
out=$1;tr=$2;shift 2;mkdir -p $out/rows $out/logs;pids=()
for ps in "$@";do pt=${ps%%:*};s=${ps##*:};p=${pt##*/};t=valve_turn;[[ $pt == */* ]] && t=${pt%%/*};n=$t-$p-heldout-$s
  g=();[ $t != valve_turn ] && g=(SUITE_GEN=1 DORA_WM_CRITIC=off)   # critic model is valve-only: its default on retry would rank gen-task attempts with valve features
  job="{\"task\":\"$t\",\"path\":\"$p\",\"seed\":$s,\"split\":\"heldout\",\"error\":\"random\",\"hard\":{\"level\":0.6,\"axes\":null,\"fix\":{}},\"out\":\"$out/rows/$n.json\",\"port\":$((8900+${#pids[@]}))}"
  if [ "$tr" = 1 ];then env "${g[@]}" DORA_TRACE=$out/trace PYTHONUNBUFFERED=1 $PY -m evalsuite.worker "$job" >$out/logs/$n.log 2>&1 &
  else env "${g[@]}" -u DORA_TRACE PYTHONUNBUFFERED=1 $PY -m evalsuite.worker "$job" >$out/logs/$n.log 2>&1 & fi
  pids+=($!);echo "started $n pid $!"
done
wait "${pids[@]}";echo done
