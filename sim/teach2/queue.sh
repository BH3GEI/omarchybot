#!/bin/bash
# queue.sh OUTDIR JOB [JOB ...] : run grasp_bench jobs one after another (one process slot). JOB = TAG:ENV:SEEDS:K, ENV =
# comma-separated VAR=VALUE (or -), e.g. stu_ho:DORA_TURN=student:1000-1007:4. Output OUTDIR/gb_TAG.jsonl + .log.
# Start detached through drun with sim/teach/bg.sh (one queue per process slot). Run from the worktree root.
out=$1; shift; mkdir -p "$out"
for job in "$@"; do
  IFS=: read -r tag envs seeds k <<< "$job"
  rm -f "$out/gb_$tag.jsonl"
  echo "$(date +%T) start $tag ($envs, $seeds, K=$k)"
  ( [ "$envs" != "-" ] && for kv in ${envs//,/ }; do export "$kv"; done
    $PY sim/gaps/grasp_bench.py "$out/gb_$tag.jsonl" "$seeds" "$k" > "$out/gb_$tag.log" 2>&1 ); rc=$?
  echo "$(date +%T) done $tag rc=$rc rows=$(wc -l < "$out/gb_$tag.jsonl")"
done
