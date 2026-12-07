#!/bin/zsh
# bg.sh TAG SEEDS 'json variants or empty' K  : start pick_bench on a compute host in the background (log sim/out/pick/TAG.log); sync code first
t=$1;sd=$2;vars=$3;k=${4:-0}
a remote-run wrapper $HOST . "mkdir -p sim/out/pick; $(env | grep '^PB_[A-Z_]*=' | grep -v PB_VARIANTS | sed 's/^/export /' | tr '\n' ';') export PB_VARIANTS='$vars'; [ -z \"\$PB_VARIANTS\" ] && unset PB_VARIANTS; nohup \$PY sim/pick/pick_bench.py sim/out/pick/$t.jsonl $sd $k > sim/out/pick/$t.log 2>&1 </dev/null & echo started \$!"
