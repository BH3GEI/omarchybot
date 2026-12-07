#!/bin/bash
# dev.sh TAG [env...]: memory path on 40 TRAIN seeds (dev set, --hard 0.6), untraced. Output diag/out/dev_TAG
tag=$1;shift
env "$@" $SUITE_PY suite.py run --tasks valve_turn --paths ${PATHS:-memory} --split train --n ${N:-40} --hard 0.6 --jobs ${JOBS:-3} --out diag/out/dev_$tag > diag/out/dev_$tag.log 2>&1
