#!/bin/bash
# trace_run.sh TAG PATHS [extra env assignments...] : traced suite run (standard eval) with arcs extracted as episodes
# finish and the 62 MB model.mjb deleted right after (the compute host disk). Output: diag/out/TAG/{suite,tr,arcs.jsonl}
tag=$1;paths=$2;shift 2
o=diag/out/$tag;mkdir -p $o
env "$@" DORA_TRACE=$PWD/$o/tr DORA_TRACE_FRC=1 DORA_TRACE_NOIMG=1 $SUITE_PY suite.py run --tasks valve_turn --paths $paths --split ${SPLIT:-heldout} --n ${N:-80} --hard 0.6 --jobs ${JOBS:-4} --out $o/suite > $o/suite.log 2>&1 &
sp=$!
sweep(){ for d in $o/tr/*/; do [ -f $d/row.json ] && [ -f $d/model.mjb ] && { $PY diag/arcs.py $o/arcs.jsonl ${d%/} >> $o/arcs.err 2>&1; rm -f $d/model.mjb; }; done; }
while kill -0 $sp 2>/dev/null; do sweep; sleep 30; done
sleep 5;sweep;echo done >> $o/suite.log
