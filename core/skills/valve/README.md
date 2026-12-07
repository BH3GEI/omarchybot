# valve — turn the orange quarter-turn lever valve (robot B) — SKELETON

Showcase task for the demo → replay → bias stack. Status: **waiting for the first
demonstration** (the valve agent's first successful agent-driven run on B).

## What a valve demo contains

- `demo.jsonl` — arm trajectory: pre-grasp → grasp (gripper close) → lift/turn the lever 90° → release → retract,
  with gripper events in the `grip` channel. Recorded on B (raw ticks are B's).
- `header.meta` (required for bias):
  - `object.ctr` — lever pivot/centre xyz in B's arm base frame at demo time (wrist depth, `valve_bot.lever`)
  - `object.angle` — lever angle (rad) before the turn
  - `base.approach` — the arm-frame target the base approach drove to (e.g. `[X, Y]` of `valve_approach.py`)

## How to make it (do not touch B until the valve agent releases it)

1. Best: the valve agent's successful run is already in B's controller log. Convert it (the flow on B writes
   `events.jsonl` at 5 Hz):
   `./b fromlog B valve <t_start_unix> <t_end_unix> meta='{"task":"valve","object":{"ctr":[x,y,z],"angle":a},"base":{"approach":[X,Y]}}'`
2. Better (30 Hz): after deploying this controller to B, wrap the next successful run:
   `./b rec B valve start` … run … `./b rec B valve stop` → `./b pull B valve`, then add `meta` to the header.
3. Or kinesthetic: `./b teach B valve s=20` (owner moves the arm).

## Replay with live bias (showcase)

`program.py` (on B): look with the wrist depth camera → lever centre now → `bias = ctr_now − meta.object.ctr`
(capped 5 cm; beyond that drive the base first, `valve_approach.py`) → `kind bias` → `kind traj demo=valve` →
look again and check the lever turned. Owner moves the valve a few cm between runs; the bias absorbs it.
