#!/bin/bash
# twin-clip before/after: everything on the compute host, same code, DORA_TWIN_COLL=off (old model, byte-identical XML) vs the default at the time
# (cam,chassis,cup; runs of 11-21 03:21-14:33). The default is now chassis: set DORA_TWIN_COLL=cam,chassis,cup to repeat them.
# nohup bash viz/tools/clip_eval.sh STAGE... > evalsuite/out/clip_eval.log    stages: val gb mr chk gen wm
O=evalsuite/out;mkdir -p $O/clipval
for st in "$@";do echo "=== stage $st $(date)"
case $st in
 val) for c in off cam,chassis,cup;do (cd sim && DORA_TWIN_COLL=$c $PY validate_twin.py) > $O/clipval/validate_$c.log 2>&1;tail -3 $O/clipval/validate_$c.log;done;;
 gb)  DORA_TWIN_COLL=off $PY sim/gaps/grasp_bench.py $O/clipval/gb_off.jsonl 0-7 4 > $O/clipval/gb_off.log 2>&1 &
      $PY sim/gaps/grasp_bench.py $O/clipval/gb_on.jsonl 0-7 4 > $O/clipval/gb_on.log 2>&1 &
      DORA_TWIN_COLL=off $PY sim/gaps/grasp_bench.py $O/clipval/gb_off_h.jsonl 1000-1007 4 > $O/clipval/gb_off_h.log 2>&1 & wait
      $PY sim/gaps/grasp_bench.py $O/clipval/gb_on_h.jsonl 1000-1007 4 > $O/clipval/gb_on_h.log 2>&1;;
 mr)  $SUITE_PY suite.py run --tasks valve_turn --paths memory,retry --split heldout --n 80 --hard 0.6 --jobs 3 --out $O/clip-on > $O/clip-on.log 2>&1;;
 chk) DORA_TWIN_COLL=off $SUITE_PY suite.py run --tasks valve_turn --paths memory,retry --split heldout --n 3 --hard 0.6 --jobs 3 --out $O/clip-offchk > $O/clip-offchk.log 2>&1;;
 gen) for c in off on;do e=();[ $c = off ] && e=(DORA_TWIN_COLL=off)
        env "${e[@]}" SUITE_GEN=1 DORA_WM_CRITIC=off $SUITE_PY suite.py run --tasks drawer_pull,door_push,cup_push,button_press,stack_blocks --paths memory,retry --split heldout --n 20 --hard 0.6 --jobs 3 --out $O/clipgen-$c > $O/clipgen-$c.log 2>&1;done;;
 wm)  for c in on off;do e=();[ $c = off ] && e=(DORA_TWIN_COLL=off)
        env "${e[@]}" DORA_WM_WORKERS=2 $SUITE_PY suite.py run --tasks valve_turn --paths wm --split heldout --n 80 --hard 0.6 --jobs 3 --out $O/clipwm-$c > $O/clipwm-$c.log 2>&1;done;;
esac;done
echo ALLDONE $(date)
