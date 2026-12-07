#!/bin/bash
S=${SCRATCH:-/tmp/dora-scratch}; mkdir -p "$S"
export DATE=2026-11-06 J2MAX=250
run(){ out=$(bash $S/step.sh B "$@" 2>&1); echo "$out" | tail -2; echo "$out" | grep -q "STOP\|Error\|timed out" && { echo ABORT; bash $S/step.sh B t_home home | tail -1; exit 1; }; }
run t_1200_2050 set 2=1200 3=2900 4=2050 1=1988
run t_1200_2350 set 4=2350
run t_1300_1688 set 2=1300 3=2800 4=2200 1=1688
run t_1300_1988 set 1=1988
run t_1300_2288 set 1=2288
run t_925_2850 set 2=925 3=2850 4=2300 1=1988
run t_1050_2600 set 2=1050 3=3070 4=2600
run t_home home
