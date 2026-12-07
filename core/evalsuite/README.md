# Evaluation suite

    python suite.py run --split heldout --n 20 --agent-n 8      # the full baseline table
    python suite.py table evalsuite/out/<run>
    python suite.py compare evalsuite/out/<runA> evalsuite/out/<runB>
    python suite.py compare --revs <commitA> <commitB> --tasks find_avoid,handle_grasp --paths retry
    python suite.py teach <task>        # rebuild plans/<task>.json (one LLM run on a train seed)
    python suite.py retrain --tasks pick_place,valve_turn --jobs 4   # re-teach (train seeds) -> run before/after (held-out) -> compare
    python suite.py tasks               # task definitions, limits, failure types

(Run from `core/` with the venv made by `ops/setup.sh`; `SUITE_PY` picks another interpreter for the workers. AISLE is found at `third_party/aisle/src`, or set `AISLE_SRC`.)

## Tasks (`evalsuite/tasks.py`)

| task | scene | randomised per seed | success (twin ground truth) | limits |
|---|---|---|---|---|
| `valve_turn` | `suite_valve` | lever root +-1.5 cm x/y, +-1 cm z; joint-zero error N(0, 0.04 rad) j2-4 | lever >= 70 deg | 600 s sim, 600 commands, 3 attempts |
| `handle_grasp` | newbot twin of A | valve x 0.39 +-2.5 cm, y +-2 cm, yaw +-0.2 rad; joint error N(0, 0.03); camera mount error 2 deg / 1 cm; prior +-1 cm | both fingers touch the handle at the `closed` frame (judge.py truth rule) | 1 contact attempt, 420 s wall |
| `pick_place` | `suite_pickplace` | 120 g purple 8x2x8 cm slab +-1.5 cm and +-0.6 rad yaw, green 13 cm square 17 cm away +-2 cm | slab centre inside the square after 1.5 s settling, resting, not in the jaws | 600 s sim, 600 commands, 3 attempts |
| `find_avoid` | `suite_findavoid` (stand-in for a room scene) | duck 57-70 cm ahead, 3 obstacles; layout accepted only if a route with 6 cm margin exists from true positions | duck at x 0.15-0.27 m, |y| <= 0.06 m in the arm frame; no robot contact with an obstacle; obstacles moved < 1.5 cm | 400 s sim, 150 commands, 3 attempts |

Seeds: train 0-199, held-out 1000-1199. Develop on train, report held-out. All runs use `--error random`.

To move a task to another scene (for example the room scene), change its line in `tasks.CONFIG`. A scene is any key of `twin.SCENES`;
the success test reads bodies by name (`duck`, `obst*` for find_avoid; `block`, `zone` for pick_place; the `valve` joint for valve_turn).

pick_place object: the twin's single-sided jaws only hold thin things (the screwdriver works, the duck and a 3 cm cube do not: tried,
`dropped`), so the slab is 2 cm thick. After the gaps gripper the pads must stay >= 6 cm above the floor (TCP keep-out), so a 5 cm slab is unreachable (no_plan, probe 0/6); it is 8 cm tall now (`SUITE_SLAB_H`). A 7 cm table was tried and dropped: its top is at the edge of the arm's workspace (keep-out / blocked).

## Paths (`evalsuite/paths.py`)

| path | what runs |
|---|---|
| `memory` | stored plan + winning variant replayed on the re-bound target; no world model, 1 attempt, no LLM |
| `wm` | stored plan, no stored variant; IK screening + physics imagination choose the variant; 1 attempt, no LLM |
| `retry` | stored plan, no world model; failed attempt -> re-survey, re-bind, next untried variant; up to 3 attempts; no LLM |
| `llm` | nothing stored; the LLM plans from the wrist views, world model on, up to 3 attempts, up to 3 LLM calls |
| `full` | (extra) memory + world model + retry, no LLM |

For `find_avoid` the same switches apply to navigation (`evalsuite/nav.py`): memory/wm/retry take the target from the stored descriptor, the LLM path
asks the LLM which segment is the duck; `wm` checks each candidate route by driving it in a belief scene built from the same point cloud
(physics, obstacles static) and takes the first collision-free one; `retry` re-surveys after a drive that ended out of reach and re-plans with a smaller margin.
`handle_grasp` has only the native path (the newbot stack has none of these mechanisms).

The plan library `plans/<task>.json` comes from one LLM episode per task on a train seed (`suite.py teach`); it is never written during evaluation.

## Failure types

`crash`, `timeout`/`step_limit` (episode limits), `llm_error` (agent call failed, no plan), `no_plan`, `skill:<what>` (last attempt's skill error: unreachable, empty_grasp,
dropped, blocked, target_lost, ...), `false_claim` (the robot said success, the twin says no), and per task:
valve_turn `no_turn`, `partial_turn`; pick_place `no_pick`, `dropped`, `missed_zone`, `still_held`, `knocked`;
find_avoid `collision`, `out_of_reach`, `not_found`, `wrong_target`, `no_route`; handle_grasp `not_found`, `unreachable`, `miss`, `abort:<reason>`.

## Statistics

Success rate with a Wilson 95 % interval. `compare`: for each cell (task, path, split) the difference B-A with Newcombe's 95 % interval, an exact McNemar
test when both runs used the same seeds (paired), and Fisher's exact test (unpaired). A cell is marked when p < 0.05. With 20 episodes a cell only resolves large differences
(about 30 points); no multiple-comparison correction is applied, so read one significant cell out of many as a hint.

## Process budget

At most 6 processes: an episode with a world model counts 2 (main + 1 rollout worker), the newbot stack 2, others 1; at most 2 LLM episodes at once.

## Suite v2: difficulty axes for valve_turn (`evalsuite/hard.py`)

    $SUITE_PY suite.py run --tasks valve_turn --paths memory,wm,retry --split heldout --n 40 --hard 0.6     # the v2 standard level
    $SUITE_PY suite.py run ... --hard 1 --axes friction                    # one axis alone
    $SUITE_PY suite.py run ... --hard 1 --axes friction --hard-set friction=0.5   # fix the per-seed draw u (sweeps)
    python evalsuite/hard_report.py evalsuite/out/<run>                     # success, true angle, failures, low/high half of each axis

`--hard 0` (or no flag) is suite v1: the new code is never entered (twin xml of all 400 seeds, start state and first wrist frame
hashed identical to 1ea3c13; 18/18 episodes identical, see twin-hard STATUS). Each axis draws u ~ U(0,1) per seed from its own
generator (seed, axis), value = nominal + LEVEL * u * (extreme - nominal); the base layout of a seed is the v1 one.

| axis | nominal (v1) -> extreme | basis |
|---|---|---|
| friction | valve frictionloss 0.08 -> 1.0 N m | real quarter-turn ball valves ~1 N m; 1.0 is also the twin arm's limit with a perfect grasp (1.0: 5/8 turned, 1.5: stalls at 12 deg) |
| lever | 6.4 cm x 8 mm -> 4.0..10 cm long, 5..14 mm thick | miniature 1/4" handles 4-5 cm, 1/2" 9-10 cm; bare steel 2-3 mm, vinyl-sleeved up to ~14 mm |
| reach | root +0..5 cm out, +-5 cm sideways, +-2.5 cm height | IK sweep: grasp at 0 and 70 deg still solvable to dx +5 cm (+4 cm at dy 6 cm, dz +3 cm) |
| clutter | none -> red neighbour handle 6-10 cm to one side + grey 3-4 cm box 4-6 cm to the other | manifold of valves / brackets, clear of the lever's swept arc |
| joint | joint-zero error N(0, 0.04) -> N(0, 0.08) rad on j2-4 | 0.08 rad = 52 ticks: an EEPROM recalibration slip |
| camera | none -> depth sigma 0.02*z^2, 8 % dropout, RGB gain 1+-0.25, pixel noise 6 | Gemini 335 class stereo depth (1-2 % at 1-2 m, z^2 law) |

Level 0.6 is the calibrated standard (retry 13/20 on train seeds 0-19; 1.0 is 4/20). See twin-hard STATUS.md for the per-axis
discrimination and the held-out baselines.
