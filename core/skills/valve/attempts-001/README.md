# valve attempts-001 — B, 2026-10-29 03:50–05:08 (NOT a successful demonstration)

The lever was never grasped, so there is no `demo.jsonl` here; the `demo-001` slot stays empty.
Run ended when the pipe was found **knocked over** (05:07, after try16: vertical-tool pose put the wrist
camera over the pipe opening; most likely the abort lift caught the rim). Owner must stand the valve up.

Files
- `state.jsonl.gz` — controller state polled at ~20 Hz on B (`valve_log.py`): joints, TCP (controller FK at the
  time), gripper, wheels, active command, lease, posture. Covers 04:10–05:00 only (logger ran 3000 s).
  NB the TCP column uses whatever `kin.DELTA` was deployed then (old model before 05:05).
- `commands.jsonl` — every command sent by the valve scripts with wall time + label, and `mark` lines for phase
  boundaries/aborts. Gaps between marks are agent thinking time (no command flowing).
- `fk_fit*.json` — on-robot model fits (see below); `frames/` — key wrist frames.

What was learned (for the next attempt)
1. Approach/align on depth works: base closes the loop on the lever, yaw so the lever points at the robot.
2. Every grasp closed on air. Root cause found late: B's FK was wrong when reaching low (fitted near rest only):
   the jaw tip that was physically touching the lever tip (motion blocked, try7) was modelled 2–3 cm lower.
   `valve_fk_fit3.py` refit from floor consistency (60 frames) + 3 contacts + lever reprojection:
   j2 +0.455 (was +0.217), j3 −0.185, depth scale 1.04 (was 0.81; pan-stereo check gave 0.75 with the old model),
   floor 0.231 m below the mount, level. Adopted in `kin.py` (`DELTA`/`FLOOR` for B). One grasp with it (try16)
   still closed empty; untested beyond that because the pipe fell.
3. Real fingertips sit ~2.7 cm behind URDF `gripper_frame_link` along the tool axis (jaw pixel rays + extrinsics):
   grasp centre `G=(0,0.003,-0.036)` in the tcp frame (`valve_run.py`).
4. With a vertical tool the wrist camera looks back/up (sees the deck or the pipe), so the grasp is blind there.
