#!/bin/zsh
# brain.sh MODEL "TASK": one planner call by the local Claude Code. The planner can ONLY run ./dora and read files
# (enforced by --allowedTools, no --dangerously-skip-permissions), so it cannot ssh, kill, or touch the base.
# Every call is logged under evidence/brain/<stamp>-<model>.json (the full JSON result, for audit).
# Usage: ./brain.sh claude-fable-5-2 "A: report state and the last grasp events"
cd "$(dirname "$0")"
M=${1:?model}; T=${2:?task}; S=$(date +%Y%m%d-%H%M%S); mkdir -p evidence/brain
SYS="You are the slow planner of the Dora robots A and B (SO-101 arm on a tethered kiwi base, controlled by an on-robot 50 Hz daemon).
Read AGENTS.md rules in spirit: arm stays folded except during a reach, gripper payload <= 0.5 kg, never lift objects, the base never moves.
You may only run ./dora (run ./dora with no arguments for its help) and read files. The robot never waits for you; you only write plans.
Answer in plain short Simplified Chinese: what you saw, what you did, what you recommend."
command claude -p --model "$M" --output-format json --max-turns 20 \
  --allowedTools "Bash(./dora:*)" "Read" --append-system-prompt "$SYS" "$T" > "evidence/brain/$S-$M.json"
python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print(d.get('result','')[:3000]);print('--- turns',d.get('num_turns'),'cost_usd',d.get('total_cost_usd'),'s',round(d.get('duration_ms',0)/1000))" "evidence/brain/$S-$M.json"
