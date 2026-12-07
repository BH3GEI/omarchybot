#!/bin/bash
# twin-mj4b: run the four groups one after another on the compute host (one suite at a time, JOBS workers).
#   nohup bash mj4b/chain.sh N STAGE[,STAGE..] [GROUP,..] > evalsuite/out/chain.log 2>&1 &
# groups: g317 = mujoco 3.17 (code defaults)   g401 = 4.0.1, speculative off   g401s = 4.0.1, speculative on
#         g401sc = 4.0.1, speculative on, DORA_TWIN_COLL=chassis,cam,cup
N=$1;STAGES=${2//,/ };GROUPS_=${3:-g317,g401,g401s,g401sc}
for S in $STAGES;do for G in ${GROUPS_//,/ };do
  case $G in
   g317)   e=(SUITE_PY=$HOME/dora/venv3170/bin/python DORA_MJ_SPEC=0);;
   g401)   e=(SUITE_PY=$HOME/dora/venv401/bin/python DORA_MJ_SPEC=0);;
   g401s)  e=(SUITE_PY=$HOME/dora/venv401/bin/python DORA_MJ_SPEC=1);;
   g401sc) e=(SUITE_PY=$HOME/dora/venv401/bin/python DORA_MJ_SPEC=1 DORA_TWIN_COLL=chassis,cam,cup);;
  esac
  env "${e[@]}" PY=${e[0]#SUITE_PY=} bash mj4b/ev.sh $G $S $N > evalsuite/out/$G-$S.log 2>&1
  echo "$(date) $G $S rc=$?"
done;done;echo ALLDONE $(date)
