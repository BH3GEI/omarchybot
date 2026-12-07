# Dora harness: world model + agent, hybrid control

One episode runs in five stages: survey, plan, imagine, execute, verify. There are three paths through it, and each
one is used only when the cheaper paths cannot handle the situation:

| path | when | cost |
|---|---|---|
| **memory** (reflex) | a task solved before; its plan and the winning variant are re-bound to the scene by segment descriptor | no LLM call; world model checks 1–2 variants |
| **wm** (search) | always before execution | IK screening of base offset × approach, then physics rollouts × kinematic-error particles (~4–6 s with 4 resident worker processes after the 2026-11 speed-up, was ~15 s; see STATUS.md) |
| **retry** (no LLM) | a real attempt failed in execution (reach, grip, slip, blocked) | re-survey, re-bind the same target, next untried variant |
| **agent** (deliberate) | new task; the world model says the plan itself is wrong (rollouts run cleanly but the object does not move toward the goal); or a real attempt failed with no execution error | LLM call with Set-of-Mark wrist views (~10 s, `kimi-for-coding-highspeed` via pi's relay key) |

Execution always goes through the fast layer: closed-loop skills, then the real `core.Controller` and its `kin` safety
gate. The robot decides success from its own perception (`verify`). Simulator ground truth is read only by `run.py`
for scoring.

```
survey (look_at x4, segment, Set-of-Mark)
   └─ memory hit? ──no──> agent.plan (LLM: target segment, object motion model, step program, success test)
   └─ screen: IK over base_dx x approach for every program waypoint (grasp, turn arc, lift)
   └─ worldmodel.imagine: belief scene from perception (voxel obstacles, target primitive + hinge/free),
        same skills code, eye-in-hand perception emulated through each error particle -> p(success), failure modes
        p = 0 for all -> agent.replan with the imagined failures
   └─ executor.run (skills.py: look, staged eye-in-hand servo, insert, close+squeeze, turn ratchet, lift, push)
   └─ verify by perception -> memory.put on success; else re-survey + agent.replan with real evidence
```

## Files

- `llm.py`: Anthropic Messages client. Reads the key at run time from pi's config (`~/.pi/agent/relay.json`, falling
  back to provider `mine` in `models.json`). The key is never copied into the repo. Override with `DORA_LLM_*`.
  Relay (frp.example.com) down? `llm.py` falls back once to direct Kimi by itself; or force it: `export DORA_LLM_PROVIDER=mine DORA_LLM_MODEL=kimi-for-coding-highspeed` (`drun.sh` already does).
- `env.py`:
  - `SimEnv` runs the twin in-process on simulated time. The real controller ticks at 50 Hz, so there is no
    wall-clock coupling.
  - `HttpEnv` talks to a gateway: the twin server, or the bot at `127.0.0.1:8877`.
- `geom.py`: planning model (kin + wrist extrinsic) and gripper geometry.
- `motion.py`: IK that puts the grasp point on the target with roll search, a generic `look_at`, and gated joint moves.
- `perception.py`: removes support planes, then segments by depth discontinuity and colour into objects and parts.
  Also draws the Set-of-Mark overlay and re-identifies tracked segments.
- `skills.py`: task-agnostic closed-loop skills:
  - `grasp` pinches across the thinnest extent, with staged servo at 7 and 4 cm.
  - Registration is translation ICP. For elongated objects, the along-axis component is anchored on the far end.
  - `turn` is a ratchet about a hinge: it re-grasps when IK runs out.
  - Also `lift`, `move`, `push`, `release`, `retreat`.
- `executor.py`: the plan DSL and the object motion model (`hinge`, `free`, `fixed`).
- `worldmodel.py`: the real2sim belief scene, `OraclePerceiver` (eye-in-hand emulation), parallel rollouts and
  particle reweighting.
- `agent.py`: prompt and JSON plan schema.
- `router.py`: the `Harness` episode loop, `Memory`, screening and verification.
- `critic.py`: optional learned success critic. `DORA_WM_CRITIC=<model.json>` ranks the candidate variants by
  p(success | survey features, variant) in about 0.25 s (the compute host, IK features included). wm path: only the top
  `DORA_WM_CRITIC_K` (default 2, 0 = none) are imagined and the wm path's own score (p + 0.5 progress) picks among them;
  retry path: the critic orders the attempts. Off by default (bit-identical to the harness without it). Current
  model for suite v2 (`--hard 0.6`): `tools_critic/models/valve_v2_mlp5.json`. Data generator, training, offline
  comparison (`offline.py`) and parity checks are in `tools_critic/`; results in twin-critic2's STATUS.md.
- `run.py`: the evaluator.
- `calibrate.py`: runs the same plan variants in imagination and in the twin and compares them (world-model calibration).

```
sim/.venv/bin/python harness/run.py --tasks valve,duck --seeds 0-2 --error random --fresh-memory
```

Results go to `out/runs/*.jsonl`, plus a third-person image per episode.

## Twin changes made for the harness (sim/)

- **Jaw collision.** The URDF convex hulls filled the gap between the fingers, so nothing could get between the jaws.
  This caused the earlier false "grasp" on the lever. Both hulls are replaced with boxes fitted to the visual meshes.
- **Jaw visibility.** The URDF jaw meshes are hidden from the wrist camera. With the fitted extrinsic they covered a
  quarter of the image, while the real wrist view only shows two small jaw tips. The real jaw and camera mount differ
  from the URDF.
- **Tabletop layout.** Props are placed clear of the chassis. Before, the screwdriver blocked the base.
- **Parked base hold.** The base velocity actuators (kv 300) let arm reaction forces slide the chassis 15 cm and turn
  it 6° within one episode. That moved the scene out of view and broke every later survey. While the base command is
  zero, `server.step` now adds heavy passive damping on the base joints. Driving is unchanged (4 cm commanded,
  4.0 cm driven).
- **World-model hooks.** `Twin` accepts a belief XML, a delta and `render=False`.

## What the twin taught (each fix is generic, not task code)

1. **Pinch across the thinnest dimension.** A single-sided V jaw closing across the 16 mm height of the lever made
   only a line contact, and the lever rotated in the jaws.
2. **Elongated objects need an end anchor.** A partial near view slides the registration along the long axis, because
   the near end falls into the 12 cm blind range.
3. **Stage the insertion.** Near the edge of the workspace, a joint-zero error of 0.04 rad bends the Jacobian: a 7 cm
   blind insert drifted 3.5 cm. The skill now re-measures the target at 7 cm and again at 4 cm.
4. **Keep hinge geometry in the hand frame.** The pivot must be corrected by the same eye-in-hand registration as the
   grasp.
5. **Turn in stages.** A single grasp cannot reach a 90° turn with this 5-DoF arm. The ratchet re-grasps, as a person
   does with a wrench.
6. **Floor objects are barely reachable from the 23 cm deck.** The gate keeps the TCP 2 cm above the floor. Top
   grasps only work 16–26 cm ahead of the arm base at 4 cm or more above the floor, so the base has to move.

## Routing rules (after eval2)

- An execution failure never goes to the LLM. In eval2, every replan after a slip or reach failure switched to a wrong
  segment or to `push`, and each replan cost 60–200 s.
- Variants are ranked by p(success) plus half the expected progress (for example, fraction of the target angle). The
  belief is coarse, so a near miss in imagination is often a success for real.
- `verify` for a hinge looks where the hinge model puts the part for the angle actually turned, then for the goal and
  smaller angles. After failed looks it rests and retries from farther away.

## World-model calibration (calibrate.py)

The same variants are run in imagination and in the twin. Fixes found this way:

- **Wrong box size.** The belief box had a square cross-section, which made an 8×16 mm lever 13×13 mm.
- **Wrong part mass.** The part was twice too heavy, so it drooped back between ratchet grasps.
- **Wrong emulated camera.** Emulated eye-in-hand perception sampled back faces on a coarse grid, which biased
  near-range registration by 7–10 mm. The servo chased that bias and the finger pushed the part away. It now samples
  only camera-facing faces every 3 mm.

## Results (twin, valve, `--error random`)

| run | seeds | truth success | robot-claimed | false claims | LLM calls | memory path |
|---|---|---|---|---|---|---|
| eval2 (before this round) | 0–3 | 2/4 | 0/4 | 0 | 12 | 0 |
| eval6 A (no experience prior) | 4–7 | **4/4** | 4/4 | 0 | 2 | 3 |
| eval6 B (prior from calib3, seeds 0–3) | 4–7 | 3/4 | 3/4 | 0 | 2 | 3 |
| eval7 A, held-out seeds (code frozen) | 8–15 | **7/8** | 6/8 | 0 | 3 | 7 |

- World model vs twin, angle correlation per variant (`calibrate.py`): 0.37 before → **0.72** after the base fix
  (calib3). Most of the earlier mismatch was the twin's chassis sliding, which the belief did not model.
- With the calibrated world model the experience prior picked the same variants. A and B differ only on seed 7, and
  4 episodes are too few to separate them.
- eval7 is the honest number: seeds 4–7 were used while fixing code. Seed 12 failed at 31°. On seed 15 the lever
  reached 95°, but verify missed it (a missed success, not a false claim).
- Still open:
  - On the way back to rest after a failed insert, the arm can hit a half-raised lever (seed 7).
  - The world model's emulated eye-in-hand view has a 7–9 mm near-range bias, and a rendered alternative was not
    stable yet.
  - The duck (floor pick) was not re-run this round.

## First real-robot session (B): measure before running tasks

Run the steps in this order. Everything runs on the robot (`real_probe.py`), and the owner watches with the e-stop at
hand.

1. `state`: confirm no other process holds the arm, base or wrist camera (rule 5).
2. `snap` at rest: a real wrist RGB-D frame through `perception.segment`. Check that the lever, the valve body and the
   floor separate the way they do in the twin.
3. `grip`: closing on nothing gives the real `GRIPPER['empty']` ticks. The twin value is 2045; AGENTS.md says about 2060.
4. Gripper geometry, done by hand with photos or a ruler, because the twin numbers are the URDF's:
   - which tcp axis the jaws close along (`valve_run.G` suggests y);
   - where the pads sit relative to `gripper_frame_link` (`GRIPPER['grasp']`).
   Without these, every grasp is off by roughly a centimetre.
5. `survey`: the four look poses through the gate. Check how far the segment centroids land from the twin's survey,
   which tells us the real kinematic error. The twin assumes 2–4 cm at the TCP.
6. Only after steps 1–5: one grasp on the lever and a 10–20° turn. Compare slip and the hinge friction with the
   twin. This is the part the world model predicts worst.

Also check whether the parked base holds when the arm pushes on the valve platform. In the twin it slid 15 cm
until the base got a parking hold.

Not for the first session: full episodes (no world model on the Orange Pi), or the LLM path (it needs the relay key
on the robot, which is the owner's call).

## Known limits

- `GRIPPER` is B's real jaw geometry, measured from the wrist image (`sim/jaw_tips.py`). The jaws close along tcp -y,
  and the grasp centre is 2.5 cm closer to the camera than with the URDF jaws.
- The twin's base has the fitted slip model (`sim/fit_base.py`). On the real robot the base is open loop; the skills
  re-observe after every base move.
- The world model's error prior is N(kin.DELTA, 0.03 rad) on joints 2–4. It is reweighted from outcomes, but not yet
  refit from images.
