# Phase 3: hybrid keypoint perception for the valve turn, trained only on episode outcome (MuJoCo twin)

Phase 3 of `nn-handwrite/PROPOSAL_dora_v2.md`, run entirely in the twin (`sim/`, scene `valve`). No real robot was used.
The harness (`harness/`) and twin (`sim/`) code was imported read-only and not edited.

## Result in one paragraph

The final keypoint net was trained by the cross-entropy method (CEM) on the twin's episode outcome alone, with no keypoint
labels. It has 19 weights. On 40 held-out seeds with `--error random` it turns the valve to at least 72° (80 % of
90°) in **34/40 episodes (85 %, 95 % CI 71–93 %)**. Its self-check agrees with the truth in 38/40 episodes, it makes
0 false claims, and it calls the LLM 0 times. The existing harness (baseline) gets 25/40 (62 %, 47–76 %) on the same seeds, with 4 false claims. On its memory path
with the LLM stubbed it wanted 11 LLM calls and made 0. Outcome-only training did **not** get off the ground when the
net had to find the keypoints among all pixels: the 122-weight pixel MLP trained with ES and the 24-weight pixel-linear
net trained with CEM both stayed flat. The first CEM run (cem1) did climb, but only by learning a cheat: it put the
keypoints in the image corners so that the arm swept the lever up while it looked around. Training worked once the
action space was made small: the net picks among keypoint proposals from the harness's own task-agnostic segmentation.
Under `--error fitted` the trained net drops to 3/20. Its keypoints are still accurate there; the failure comes from
the grasp approach it learned (`side`), which collides under that error. Details, caveats and the full table follow.

## What is hand-written and frozen, what is trained

```
wrist RGB-D ──> [keypoint net: TRAINED]  ──> root, tip image positions + 3D (depth, planning model)
                                               │
                 [frozen, hand-written]        ├─ gate: a part the gripper can act on (2–15 cm long, >= 2 cm above floor, <= 0.6 m)
                                               ├─ part points = surface points within 1.2 cm of the root–tip segment
                                               ├─ hinge: pivot = root, axis = horizontal ⟂ lever (tip goes up), 90° target
                                               ├─ grasp point = middle of root–tip (harness skills: look, staged eye-in-hand servo, ratchet turn)
                                               │   servo views re-run the net; near views anchor on the root, keep the known direction/length
                                               └─ self-check: re-look where the hinge model predicts, net again,
                                                  angle(root→tip before, after) >= 72° -> claim success
```

- `kp.py`: the nets and the frozen geometry (`lever_seg`, `hinge_from`, `lever_angle`, `KeypointPerceiver`).
- `episode.py`: one episode, i.e. the frozen procedure, plus up to 3 attempts in eval (re-look, measure the present
  angle, turn the rest). It uses `harness/skills.py` unchanged; only the perceiver is replaced. It has no world
  model and no LLM.
- Ground truth (`twin.truth()`) is read only to compute the reward after an episode, and in `eval.py` for scoring and
  diagnostics: the pixel error of the keypoints against the true lever ends, and the oracle ceiling.

### The final net (`weights/kpnet_proposal.npy`, `kp.ProposalKeypointNet`, 19 weights)
- The harness's `perception.segment` is task-agnostic: depth discontinuities plus colour parts, with no classes. It
  proposes segments. Each segment yields two proposals: its long-axis ends as (root, tip), in both orders.
- A linear scorer over 16 generic proposal features picks one. The features are colour (saturation, value, hue
  circle), extents, height, point count, part/object flag, centroid distance and height, the root−tip differences in
  distance and height, and the length. The chosen ends are the keypoints; `eval.py` logs their image projections.
- 3 more weights are logits for the grasp approach (oblique / side / steep), taken by argmax. These are the
  "few output parameters" alternative.
- The learned weights are readable. The net prefers saturated, thin (ext1 −1.39), high (z +1.42), short segments,
  and puts the root on the end **farther** from the robot (Δradial +0.54). That is the lever with the correct pivot.
  It chose the `side` approach. On held-out frames its median keypoint error against the true lever ends is
  16 px (root) and 10 px (tip).

## Training (outcome only)

reward = min(valve°, 90)/90 + 1·[valve° ≥ 72] + 0.5·[robot's self-check == that outcome]. Variants follow, each
introduced after the previous run failed:

| run | net (weights) | method | reward gate | episodes (train + val) | outcome |
|---|---|---|---|---|---|
| es1 | pixel MLP 12→8→2 + spatial softmax (122) | OpenAI-ES, 8 antithetic pairs | none | 576 + 64 | **flat**: val success 0–1/8, median pixel error 105–140 px root / 200 px tip throughout; stopped at gen 36 |
| cem1 | pixel-linear 12→2 + spatial softmax (24) | CEM, pop 24, 2 seeds | none | 624 + 16 | climbed to 3/8 val successes, but by **reward hacking**: keypoints in opposite image corners (3D "lever" 1.6 m long); the `look` motion toward that target swept the arm into the lever and knocked it to the 94° stop. Self-check said "no", correctly |
| cem2 | same as cem1 | CEM | + frozen part gate, zero turn reward on a collision | 1440 + 48 | **flat at exactly 0**: not one of 1440 candidates got the lever to move |
| cem3 | proposal net (16) | CEM | collision zero | 624 + 16 | flat (collision zeroing also removed honest partial turns); stopped at gen 13 |
| cem4 | proposal net + approach (19) | CEM, pop 24, 2 seeds, σ0 1 | turn reward only if the robot's gripper **held** a part (its own signal) | 960 + 32 | slow climb: by gen 5 it found the lever (val pixel error 51/81 px), but the root/tip order was wrong (Δradial −0.32); 0 val successes, 14° mean |
| **cem5** | same, warm start from cem4 | CEM, pop 16, 3 seeds, elite 4, σ0 0.5 | held | 720 + 24 | val success 6/8 at gen 5, 7/8 at gens 10 and 15; pixel error 16/9 px. **Final weights = gen 15** |

Episodes behind the final net: **1680 training + 56 validation** (cem4 + cem5). All runs together used about 5,100
twin episodes. Validation seeds are 2000–2007 and training seeds are ≥ 10000, so neither overlaps the eval seeds.
Full curves are in `out/curves.txt`; logs are in `out/train/<run>/log.jsonl`. One CEM generation took 45–100 s with
8 processes. The training code changed between runs (the gate came before cem2; the `held` tracking and the approach
output came before cem4). Each run used the code as it was when it ran.

## Results (held-out seeds, success = true valve angle ≥ 72°)

Eval logs: `out/eval/*.jsonl`, one JSON line per episode. Baseline copies are `out/eval/baseline_*.jsonl`; their
full console logs and third-person images are in `out/baseline/`. Table:
`sim/.venv/bin/python phase3/summarize.py phase3/out/eval/*.jsonl`. `out/viz_cem1_exploit_seed2000.jpg` shows cem1's
corner keypoints (red = root, blue = tip, green = true lever ends).

| method | error mode, seeds | success ≥ 72° | 95 % CI (Wilson) | ≥ 70° | mean ° | self-check agrees | false claims / missed | LLM calls | training episodes |
|---|---|---|---|---|---|---|---|---|---|
| **ours** (trained proposal keypoint net + frozen geometry) | random, 8–47 | **34/40 (85 %)** | 71–93 % | 34/40 | 79.6 | **38/40 (95 %)** | 0 / 2 | **0** | 1680 (+56 val) |
| baseline (harness, memory path, LLM stubbed) | random, 8–47 | 25/40 (62 %) | 47–76 % | 27/40 | 72.5 | 36/40 (90 %) | 4 / 0 | 11 wanted, 0 made (+1 to create the memory, normally) | 0 |
| ours | fitted, 8–27 | 3/20 (15 %) | 5–36 % | 3/20 | 21.5 | 20/20 | 0 / 0 | 0 | 1680 |
| baseline | fitted, 8–10 | 0/3 (0 %) | 0–56 % | 0/3 | 43.6 | 3/3 | 0 / 0 | 3 wanted | 0 |
| control: untrained proposal net | random, 8–47 | 0/40 | 0–9 % | 0/40 | 0.0 | 40/40 | 0 / 0 | 0 | 0 |

- Ours vs baseline on random: 34/40 vs 25/40, Fisher exact p = 0.04 (two-sided).
- Ours uses up to 3 attempts, the same as the baseline. 29/40 of ours succeeded on the first attempt.
- `fitted` is one fixed joint-offset set, so the baseline is deterministic there: all 3 seeds gave exactly 43.6°.
  For ours, the seed varies only the look-pose jitter.
- Wall time per episode: ours about 10 s on 1 process. The baseline takes about 150 s, using 7 world-model
  processes. The machine was shared and loaded.

Diagnostics (GT keypoints or test-time overrides, not comparable results):

| run | success ≥ 72° | self-check agrees | false claims |
|---|---|---|---|
| oracle: true lever ends as keypoints, oblique approach (`oracle_oblique_random`) | 18/40 | 36/40 | 1 |
| oracle: true lever ends, side approach (`diag_oracle_side_random`) | 16/40 | 37/40 | 2 |
| trained net, approach overridden to oblique, fitted (`diag_ours_fitted_oblique`) | 15/20 | 16/20 | 4 |

- **Self-check accuracy** = the robot's own claim agrees with the truth (≥ 72°). "False claims" means claimed but
  < 72°. "Missed" means ≥ 72° but not claimed.
- **LLM calls**:
  - Ours never calls the LLM.
  - The baseline ran on its memory path with the LLM stubbed (see below). The column counts the calls the harness
    *wanted* to make: the stub raises, the harness counts the call, and it falls back to its no-LLM retry.
  - On top of that, the baseline normally needs ≥ 1 real call per new task to create the memory. In eval7 it used 3
    real calls on 8 seeds.
- Training episodes: ours 1680 (+56 val). The baseline needs none; its skills and world model were hand-tuned on
  seeds 0–7 (harness README).

### Baseline: what exactly was run
- `baseline_run.py` is a copy of `harness/run.py` with the harness imported unchanged. It runs the full pipeline:
  survey, memory, IK screening, world-model imagination with 3 particles × variants on 7 worker processes, skills,
  verify, and retries.
- **The LLM relay returned HTTP 403 on 2026-11-06**, so not even the bootstrap call was possible. The skill memory
  was instead built by `baseline_memory.py` without an LLM:
  - The plan and winning variant are copied from the LLM's own answer in `harness/out/eval7.log`: hinge,
    pivot far_end, up, grasp auto, turn 90, then oblique.
  - The target descriptor is the orange lever segment from a survey on seed 0.
- During the eval, the memory and the experience prior are read-only, so episodes do not learn from each other. The
  LLM is stubbed.
- For the real-LLM baseline, see harness eval7 (seeds 8–15, same code): 7/8 at ≥ 70°, 6/8 at ≥ 72° (seed 11 reached
  70.5°), and 3 LLM calls. Our stubbed run reproduces eval7's angles exactly on seeds 8–10, which checks that the
  setup is equivalent.

### Diagnostics (not results; they use ground truth or test-time overrides)
- `oracle_oblique_random`: the true lever ends (3 mm in) as keypoints, with the same frozen geometry and the oblique
  approach: 18/40. With the side approach the oracle gets 16/40 (`diag_oracle_side_random`). The trained net (34/40)
  therefore beats "perfect" hand-defined keypoints with either approach. The keypoints that work best with this
  frozen geometry and these skills are the visible ends of the segmented part, where outcome training put them. They
  are not the true lever ends a labeller would mark. Part of the oracle's handicap is its crude depth lookup when a
  true end falls in the camera's 12 cm blind range.
- `init0_random`: an untrained proposal net: 0/40. It mostly picks floor patches, which the frozen gate rejects.
- `diag_ours_fitted_oblique`: the same trained net under `fitted` with the approach overridden to oblique: 15/20,
  but with 4 false claims. This override was chosen after seeing the test result, so it is **not** a valid score. It
  only shows that the fitted failure comes from the learned approach choice, not from the keypoints.

## What worked, what did not (honest discussion)

- **Outcome-only training of a keypoint detector over raw pixels did not get off the ground** in ~2,600 episodes.
  - A 1-to-2-cm grasp target out of ~25k pixels, followed by a 4-grasp ratchet that must all work, gives a reward
    that is essentially always zero.
  - The only gradient available at the start came from physically knocking the lever.
  - ES on the 122-weight MLP stayed at chance.
- **Outcome-only reward is hackable.** cem1 learned to turn the valve by sweeping the arm into it. We closed this
  with two hand-written rules, both from the robot's own signals and not from ground truth:
  - a frozen "graspable part" gate in the geometry;
  - turn reward only when the gripper reported holding a part.
  - This is the kind of rule phase 3 says must be written by hand.
- Even the final policy reaches some successes by contact: in 19 of the 34 random-seed successes, the last attempt
  ended `blocked`. A typical case: the grasp turned the lever 38°, and the next re-grasp approach then pushed it up
  to the 94.5° stop (seed 9; this is the harness's own ratchet behaviour). The baseline has the same pattern: 7 of its 25 successes ended with an error in the last attempt.
  The twin counts that as turned; a real valve with a detent might not. 15/34 successes ended cleanly.
- **Reducing the action space worked.** With a generic proposal mechanism, so that the net chooses among about 20
  candidate keypoint pairs rather than pixels, plus a warm-started second CEM stage, the net reached 7/8 validation
  successes within 1680 episodes. It ended at 34/40 held out, with interpretable weights and accurate keypoints
  (16/10 px). The price is that the keypoints can only land on segment ends. The learned part is a *selector* over
  generic proposals, not a free pixel regressor.
- **Self-check** with the frozen angle geometry is good: 95 % agreement on random seeds and 0 false claims. The
  self-check angle from the keypoints tracks the truth within about ±10°. Two misses: in both, the lever was at
  94.5° but the re-look did not find the part again.
- **Generalisation to `fitted` error is poor (3/20).** The approach logits were trained only under `random` error,
  and the `side` approach collides under the fitted joint offsets. The keypoints themselves transfer (14/7 px). The
  baseline's world model re-picks the variant per scene, but under `fitted` it also fails (0/3, 43.6°).
- Twin quirk found along the way: the twin renders with the principal point mirrored about the image centre (about
  8 px in x), relative to the intrinsics the planning model uses. Only the diagnostics here compensate for it
  (`episode.project_true`); the robot code does not.

## Commands

```
cd dora-control
# training (8 processes), as run
sim/.venv/bin/python phase3/train_es.py  --tag es1 --gens 150 --pairs 8 --workers 8              # stopped at gen 36
sim/.venv/bin/python phase3/train_cem.py --tag cem2 --gens 30 --pop 24 --k 2 --elite 6 --workers 8   # (cem1 = same before the gate)
sim/.venv/bin/python phase3/train_cem.py --net proposal --reward held --tag cem4 --gens 20 --pop 24 --k 2 --elite 6 --sigma0 1.0 --min-sigma 0.1 --workers 8
sim/.venv/bin/python phase3/train_cem.py --net proposal --reward held --tag cem5 --init-mu phase3/out/train/cem4/mu_g020.npy \
    --gens 15 --pop 16 --k 3 --elite 4 --sigma0 0.5 --alpha 0.5 --min-sigma 0.2 --seed 5 --workers 8
cp phase3/out/train/cem5/mu_g015.npy phase3/weights/kpnet_proposal.npy
# eval (ours)
sim/.venv/bin/python phase3/eval.py --theta phase3/weights/kpnet_proposal.npy --seeds 8-47 --error random --attempts 3 --tag ours_random
sim/.venv/bin/python phase3/eval.py --theta phase3/weights/kpnet_proposal.npy --seeds 8-27 --error fitted --attempts 3 --tag ours_fitted
sim/.venv/bin/python phase3/eval.py --oracle --seeds 8-47 --error random --attempts 3 --tag oracle_oblique_random
sim/.venv/bin/python phase3/eval.py --init 0 --seeds 8-47 --error random --attempts 3 --tag init0_random
# baseline
sim/.venv/bin/python phase3/baseline_memory.py
sim/.venv/bin/python phase3/baseline_run.py --seeds 8-47 --llm stub --error random --tag eval_random
sim/.venv/bin/python phase3/baseline_run.py --seeds 8-10 --llm stub --error fitted --tag eval_fitted
# table, curves, a heatmap picture for the pixel nets
sim/.venv/bin/python phase3/summarize.py phase3/out/eval/*.jsonl
sim/.venv/bin/python phase3/curve.py phase3/out/train/cem5/log.jsonl
```
`eval.py` uses seeds 8–47. The harness tuned on seeds 0–7, and eval7 used 8–15 once with frozen code. Our training
and validation never touched seeds below 2000.

## Left to do
- Make the approach choice per scene instead of a global learned argmax. One option: condition it on the proposal
  features. Another: let the baseline's world model pick it. This should fix `fitted`.
- Retry the pixel-level net with a curriculum: warm-start its heatmap from the proposal net's choices (still with no
  labels), then let outcome training refine it beyond segment ends.
- Penalise success-by-push. A real-valve check needs a detent or a stiffer joint in the twin.
- Rerun the baseline with the real LLM once the relay works again. Its LLM-call count in the table above is "calls
  wanted", not calls made.

## Follow-up (2026-11-06, later): per-scene grasp approach, clean-turn metric

All code is in `followup/`. Old files, results and weights are unchanged. New weights: `weights/approach_policy_ap1.npy`,
`weights/approach_policy_ap2.npy`, `weights/servo_abort_threshold.json`. New eval logs: `out/eval/fu_*.jsonl`. New
training logs: `out/train/fu_ap1/`, `out/train/fu_ap2/`, `out/fu_ap*.log`. The keypoint net (`kpnet_proposal.npy`) is
frozen throughout.

### What was built
- `followup/episode2.py` copies `episode.run_episode` and changes three things:
  1. The approach comes from a per-scene policy.
  2. It adds two frozen switch rules that use only robot signals (below).
  3. It records clean-turn data. Ground truth is used for scoring only.
- `followup/approach.py` is the per-scene policy, `ApproachPolicy`, with 18 weights. For each approach a, the logit is
  `B[a]·s + w·phi_a`.
  - Scene features `s`: residual height and slope of the floor plane at the look pose (depth plus planning model, as a
    calibration-error signal), and the lever centre's radius and height.
  - Pre-check features `phi_a`, computed in the **planning model only**:
    - IK feasibility of pregrasp, stand-off and insert (harness `Motion.solve`);
    - the fraction of the 10–90° turn arc that a held grasp can follow (same pitch-follow rule as `Skills._arc`);
    - clearance of the finger line from the observed non-lever cloud.
- **Fallback rule (robot signal).** If an attempt ends blocked, stalled, unreachable or rejected and the gripper never
  reported holding, that approach is dropped for the episode. The next attempt uses the best remaining approach.
- **Servo pre-check (robot signal, no contact).** The eye-in-hand servo makes its first correction at the 7 cm stand-off,
  before the insert. If that correction is larger than a threshold, the `side` approach is abandoned in the same attempt
  and the next-ranked approach is used.
  - The threshold (12.5 mm) is one scalar, set by `followup/calib_servo_threshold.py`.
  - It comes from 48 **training** episodes: seeds 50000–50047, domain-randomised joint error with sd 0.09.
  - It was fitted to the robot's own "blocked without holding" outcome. It agrees with that outcome in 32/42 episodes.
- **Training (CEM, outcome only, no labels).** `followup/train_approach.py`.
  - **ap1**: twin random error, 2 attempts, reward on held progress. Run for 640 + 16 episodes and stopped at gen 10
    after it collapsed: all 64 candidates chose `side` first, so their rewards were identical.
  - **ap2**: domain-randomised joint error, sd 0.09 on joints 2–4 (the twin's random error uses 0.04), 3 attempts,
    high-water-mark reward. 640 + 24 episodes. **The sd was chosen after we had seen that `fitted` fails. The fitted
    delta itself was never used for training or for the threshold.**
  - Training seeds are 30000+ and 40000+ (the per-approach comparison) and 50000+ (the threshold). Validation seeds
    are 2000–2007. Neither set overlaps the eval seeds.

### Clean-turn metric
`episode2` samples the true valve angle after every gateway command. Each rise of the angle's high-water mark counts as
*held* if the gripper reported holding at that moment, and as *push* otherwise. **Clean success** means: final angle
≥ 72° **and** at least 72° of new angle was gained while held. (In the twin, the lever falls back when released. Lifting
it again to a height it already reached is therefore not counted twice.)

Two other variants are logged:
- `clean_ok_strict`: every positive increment while not holding is removed.
- `clean_ok_v0`: the sum of hold intervals. This was the first definition and is what the ap1 reward used. It
  over-counts.

The baseline has no per-command truth trace. From its console log only a proxy is available: the robot's own commanded
arc while holding (the `turned N/90 with grasp k` lines) must be ≥ 72°, and the episode must succeed
(`followup/clean_from_logs.py`). The same proxy is computed for ours, column "held-cmd".

### Results (held-out seeds; success = true valve angle ≥ 72°; 95 % Wilson CI)

| method | error, seeds | success ≥ 72° | 95 % CI | **clean success** | 95 % CI | held-cmd proxy | self-check agree | false claims | training episodes |
|---|---|---|---|---|---|---|---|---|---|
| old: net + global `side` (README above) | random, 8–47 | 34/40 (85 %) | 71–93 % | — | | | 38/40 | 0 | 1680 |
| old, re-run instrumented (`fu_old_random`, reproduces 34/40 exactly) | random, 8–47 | 34/40 (85 %) | 71–93 % | 12/40 (30 %) | 18–45 % | 16/40 | 38/40 | 0 | 1680 |
| **new: ap2 + fallback + servo pre-check (`fu_ap2s_random`)** | random, 8–47 | **33/40 (82 %)** | 68–91 % | 10/40 (25 %) | 14–40 % | 16/40 | 37/40 | 3 | 1680 + 640 (+24 val, +48 threshold) |
| ap2 + fallback only (`fu_ap2_random`) | random, 8–47 | 33/40 (82 %) | 68–91 % | 11/40 (28 %) | 16–43 % | 16/40 | 38/40 | 2 | same |
| ap1 + fallback (`fu_ap1_random`) | random, 8–47 | 32/40 (80 %) | 65–90 % | 11/40 (28 %) | 16–43 % | 16/40 | 39/40 | 1 | 1680 + 640 |
| baseline (harness, LLM stubbed) | random, 8–47 | 25/40 (62 %) | 47–76 % | n/a (no trace) | | **23/40** | 36/40 | 4 | 0 |
| old (`ours_fitted` / `fu_old_fitted`) | fitted, 8–27 | 3/20 (15 %) | 5–36 % | 0/20 | 0–16 % | 2/20 | 20/20 | 0 | 1680 |
| **new: ap2 + fallback + servo pre-check (`fu_ap2s_fitted`)** | fitted, 8–27 | **13/20 (65 %)** | 43–82 % | 1/20 (5 %) | 1–24 % | 9/20 | 15/20 | 5 | as above |
| ap2 + fallback only (`fu_ap2_fitted`) | fitted, 8–27 | 10/20 (50 %) | 30–70 % | 0/20 | 0–16 % | 7/20 | 14/20 | 6 | |
| ap1 + fallback (`fu_ap1_fitted`) | fitted, 8–27 | 5/20 (25 %) | 11–47 % | 0/20 | 0–16 % | 4/20 | 17/20 | 3 | |
| baseline | fitted, 8–10 | 0/3 | 0–56 % | n/a | | 0/3 | 3/3 | 0 | 0 |

- **Fitted:** 13/20 vs the old 3/20 (Fisher two-sided p = 0.003). Fallback alone gives 10/20 (p = 0.04 vs old). The
  difference between 13/20 and 10/20 is not significant (p = 0.52).
- **Random:** 33/40 vs the old 34/40 (p = 1.0). There is no gain and no measurable loss. Against the baseline,
  33/40 vs 25/40 gives p = 0.08; the old net's 34/40 vs 25/40 gave p = 0.04.
- The new rows all try `side` first. In `fu_ap2s_fitted` the servo pre-check aborted `side` before contact in **20/20**
  episodes (correction 14–26 mm), and the arm then took `oblique`. In `fu_ap2s_random` it aborted in 5/40 episodes:
  - 2 of the 5 were the IK-unreachable seeds 10 and 27 (54–60 mm); both still fail;
  - 3 were false alarms (13.5–15 mm).
  - The "first approach" counts printed by `summarize2.py` show the approach that was finally executed in attempt 1.
- **Cost.** Wall time per episode is 13.5 s on random (old 8.7 s) and 23.5 s on fitted (old 8.3 s). LLM calls: 0.
- **Clean turns are rare for every variant of ours.** With pushes not counted as success:
  - random: 12/40 (old), 10/40 (new);
  - fitted: 0–1/20.
  - The typical pattern with `side`: the held ratchet reaches about 65–70° and stops (`blocked` at 70° commanded). The
    next re-grasp approach then pushes the lever to the 94.5° stop.
  - On the held-cmd proxy, the baseline (oblique, 4-grasp ratchet chosen by its world model) turns more cleanly: 23/40
    vs our 16/40.
  - Stricter variant (`clean_ok_strict`): 5/40 for both old and new on random.
- `out/eval/fu_superseded/` holds the first run of these evals. It was stopped and re-run after the high-water-mark
  metric was added. Its success numbers are the same as the re-run's.

### What did not work (honest list)
- **The learned approach head never became per-scene.**
  - Both CEM runs converged to `side` first in every scene.
  - ap1 then put `steep` second in many scenes: 18 `steep` attempts in 20 fitted episodes. Its weight on the IK-ok
    pre-check came out negative (−1.1), which favours the approach the planning model calls infeasible. That fallback
    order is bad: `steep` stalls and pushes the lever, and fitted got only 5/20.
  - ap2 learned `side` > `oblique` > `steep`. It made **exactly the same choices** as the untrained hand ordering
    (`followup/policy_init_fallback.npy`, `fu_init_fallback_*`) on all 60 eval episodes.
  - Training seeds compared with fixed first approaches: side 18/24, oblique 12/24, steep 13/24
    (`fu_trainseeds_const_*`). Under random error, `side` is best for this keypoint net almost everywhere, so CEM had
    nothing per-scene to find.
  - (The `fu_trainseeds_*` files were written before the high-water-mark fields existed. Their "clean" column uses the
    v0 definition and their held column reads 0.)
- **The planning-model pre-check carries almost no information.**
  - IK feasibility was 1 for `side` even in episodes where `side` then failed as `unreachable`. Seeds 10 and 27 still
    fail.
  - The arc fraction and the clearance barely vary between scenes.
  - The floor-plane residual also gave no signal: under `fitted` it is −3 to −4 cm, which is inside the random-error
    range (`followup/probe_floor.py`). At the look pose the joint-2 and joint-4 errors partly cancel.
- **The per-scene gain is a hand-written rule, not a learned one.** It comes from two rules on robot signals: the servo
  correction at 7 cm and "blocked without holding". Only the 12.5 mm threshold was fitted, and that on training
  outcomes.
  - The servo signal was found by **looking at failed `fitted` episodes**: seed 13, then `followup/probe_servo.py` on
    seeds 2000–2011, which shows fitted 13–29 mm vs random 4–13 mm. This design step saw the fitted condition. The
    threshold did not.
- **Self-check got worse under fitted with the oblique fallback:** 5–6 false claims, against 0 before. After a pushed
  or partial first attempt, the keypoint angle overestimates the turn by up to 50°: seed 16 claimed 118° when the true
  angle was 54°. The old `diag_ours_fitted_oblique` showed the same thing (4 false claims). We did not fix this.
- **Random-error success did not improve** (34 → 33). The servo pre-check costs 3 false aborts there.
- **The baseline's clean metric** exists only as the commanded-arc proxy. We did not re-run the baseline with the
  instrumented episode, which would take about 150 s × 40 episodes on 7 processes.
- We did not re-run the `diag_ours_fitted_oblique` override (15/20) with the clean metric.

### Commands
```
cd dora-control
sim/.venv/bin/python phase3/followup/train_approach.py --tag ap1 --gens 15 --pop 16 --k 4 --elite 4 --workers 6   # stopped after gen 10
sim/.venv/bin/python phase3/followup/train_approach.py --tag ap2 --gens 10 --pop 16 --k 4 --elite 4 --attempts 3 --error-sd 0.09 --reward hwm --min-sigma 0.3 --sigma0 0.7 --seed 1 --workers 6
cp phase3/out/train/fu_ap1/mu_g010.npy phase3/weights/approach_policy_ap1.npy; cp phase3/out/train/fu_ap2/mu_g010.npy phase3/weights/approach_policy_ap2.npy
sim/.venv/bin/python phase3/followup/calib_servo_threshold.py            # -> weights/servo_abort_threshold.json
phase3/followup/run_evals.sh; phase3/followup/run_evals_init.sh; phase3/followup/run_evals_ap2.sh; phase3/followup/run_evals_ap2s.sh
sim/.venv/bin/python phase3/followup/summarize2.py phase3/out/eval/fu_*_random.jsonl phase3/out/eval/fu_*_fitted.jsonl
sim/.venv/bin/python phase3/followup/clean_from_logs.py                 # baseline held-cmd proxy from its console log
```
Processes: every run used at most 6 workers. The PIDs that were started are recorded in `followup/pids_*.txt`. Only
those PIDs and their direct children were ever stopped.

## Follow-up 2 (2026-11-06, evening): why the held turn stalls at 65–70°, a measured ratchet, and a self-check fix

All new code is in `followup2/`. The harness, the twin and all earlier files, weights and results are unchanged. The keypoint
net (`kpnet_proposal.npy`), the approach policy (`approach_policy_ap2.npy`) and the servo pre-check threshold are the
ones from Follow-up 1 and were not retrained. New eval logs: `out/eval/fu2_*.jsonl` (held out) and
`out/eval/fu2dev_*.jsonl` (development, training seeds). Console logs: `out/fu2/`.

### Diagnosis (twin ground truth, development seeds 60000+ only)
`followup2/diag_turn.py` records, for every gateway command, the motion label, the true valve angle, the jaw contacts
and (at each close) where the jaws really touch the lever. Findings on seeds 60000–60006, random error:

1. **The held arc does not stall; it runs out of IK.** In the harness's `_arc` the tool pitch turns with the lever
   (rigid grasp). With `side` (pitch 0.25 rad) the arm cannot reach the follow pitch beyond about 0.95–1.1 rad at the
   lever, so each held arc ends after **about 40°** (`unreachable`, not a stall). Every probed position is still
   reachable at the old pitch (`diag_turn.py` arc_stop probe). In the planning model, the arc range depends almost
   only on the start pitch: 45° from 0.25 rad and 55° from −0.05 rad (`followup2/probe_arc_range.py`).
2. **The commanded arc overstates the lever angle.** The commanded radius about the estimated pivot was 31 mm,
   against a true contact radius of 41 mm (seed 60000), so the pivot estimate sits about 1 cm inside the lever.
   A 40° command gave 36–37° of lever. Replacing the pivot with the true hinge (diagnostic `oracle_pivot`) did
   **not** lengthen the arc: it still ended at 40°.
3. **The second grasp is often bad, and the gripper's holding signal does not show it.** The ratchet re-grasps at the
   middle of the raised lever. In seeds 60000 and 60002 the moving jaw closed on the **valve body**, at a true contact
   radius of 5.8 mm from the hinge. The jaw stalled there, so `holding` read True. The jaw ticks (2212–2247) fall
   inside the normal range (2166–2268), so the jaw position cannot detect it. The next arc then gains only about 27°
   for 40° commanded.
4. **This produces the 65–70° pattern:** about 37° from the first arc plus about 30° from the second, measured by the
   commanded sum as "70–80°". The third re-grasp meets a near-vertical lever. At the 4 cm stand-off the near view
   has only 16–31 points, and the eye-in-hand registration jumps 32–34 mm (seeds 60000, 60006). The insert then
   drives into the lever and pushes it to the 94.5° stop.
5. After release the lever falls back about 0.5° per gateway command. A full re-look at the look pose costs 12–14°.
6. **Self-check over-reporting comes from a root/tip swap.** Near vertical, the proposal net's root/tip order is
   arbitrary. The old `verify` used the *unsigned* angle between root→tip directions, so it read 180°−x: seed 60000
   read 100.8° for a true 74°. On the held-out `fu_ap2s` runs, 17 of 96 self-check readings were more than 15° too
   high, by up to +59°.

### What was changed (robot signals only)
`followup2/skills2.py` (subclass of the harness `Skills`; one method copied) and `followup2/episode3.py` (copy of
`followup/episode2.py`). The final configuration "D" is:

- **Measured ratchet** (`Skills2.turn2`). The ratchet already observes the lever before every re-grasp. The lever angle
  is now measured from that view by the keypoint net, as the signed rotation about the hinge axis (below). The turn
  continues from the measured angle instead of the sum of commanded arcs. It stops without a further re-grasp once
  the measured angle reaches the target.
- **Re-grasp pitch from the planning model** (`plan_arc_range`, `range_pitch`). For each candidate pitch from −0.2
  to 0.9 rad, IK checks the pregrasp, the insert and the rigid-follow arc. The re-grasp uses the pitch whose arc
  covers most of the remaining angle. It is usually −0.2 to 0.2 rad, giving 45–55° per grasp instead of 40°.
- **Re-grasp at 65 % of the observed root→tip span** instead of the middle, with the root taken as the end nearer the
  pivot. This keeps the jaw off the valve body. The constant is a frozen hand rule, chosen on dev seeds.
- **Near-view servo guard** (copied `grasp`). A correction at the 4 cm stand-off larger than 20 mm is not applied.
  The signal is the servo's own correction.
- **Overshoot to the end stop.** The arc is commanded to the target + 15°. A joint `Stall` after the target has
  been passed is treated as the end stop, not as `blocked`. (`lag_comp` scales the next arc by the measured/commanded
  ratio of the previous one, clipped to [1/1.4, 1]. It rarely acts, because the measured angle tends to read
  slightly high.)
- **Self-check fix (`verify2`, `oriented_angle`).** The angle is the signed rotation about the hinge axis between the
  first-look lever and the lever measured at the check pose. The root/tip order comes from which end is nearer the
  pivot, not from the net. The same function measures the present angle on retries. The claim still comes only from
  camera keypoints after the attempt; the commanded arcs only choose where to look. Configuration "V" is this fix
  alone, on top of Follow-up 1's procedure.

Everything else (keypoint net, approach policy + fallback, servo pre-check at 7 cm, 3 attempts, 72° claim threshold)
is as in `fu_ap2s`. LLM calls: 0.

### Results (held-out seeds; 95 % Wilson CIs; p = Fisher exact, two-sided, vs `fu_ap2s` of the same error mode)

| method | error, seeds | success ≥ 72° | clean success | false claims | self-check agree | mean ° | p success / p clean |
|---|---|---|---|---|---|---|---|
| old net + global `side` (`fu_old_random`) | random, 8–47 | 34/40 (85 %) [71–93] | 12/40 (30 %) [18–45] | 0/40 [0–9] | 38/40 | 79.6 | |
| Follow-up 1: ap2 + fallback + servo pre-check (`fu_ap2s_random`) | random, 8–47 | 33/40 (82 %) [68–91] | 10/40 (25 %) [14–40] | 3/40 (8 %) [3–20] | 37/40 | 83.2 | ref |
| V: + oriented self-check only (`fu2_V_random`) | random, 8–47 | 35/40 (88 %) [74–95] | 10/40 (25 %) [14–40] | 2/40 (5 %) [1–17] | 38/40 | 85.4 | 0.76 / 1.0 |
| **D: + measured ratchet, range pitch, 65 % re-grasp, near-servo guard, overshoot (`fu2_D_random`)** | random, 8–47 | **34/40 (85 %)** [71–93] | **22/40 (55 %)** [40–69] | 3/40 (8 %) [3–20] | 32/40 | 85.6 | 1.0 / **0.012** |
| old (`fu_old_fitted`) | fitted, 8–27 | 3/20 (15 %) [5–36] | 0/20 [0–16] | 0/20 [0–16] | 20/20 | 21.5 | |
| Follow-up 1 (`fu_ap2s_fitted`) | fitted, 8–27 | 13/20 (65 %) [43–82] | 1/20 (5 %) [1–24] | 5/20 (25 %) [11–47] | 15/20 | 73.2 | ref |
| V (`fu2_V_fitted`) | fitted, 8–27 | 13/20 (65 %) [43–82] | 2/20 (10 %) [3–30] | 3/20 (15 %) [5–36] | 15/20 | 74.4 | 1.0 / 1.0 |
| **D (`fu2_D_fitted`)** | fitted, 8–27 | **19/20 (95 %)** [76–99] | **14/20 (70 %)** [48–85] | **0/20** [0–16] | 19/20 | 92.1 | **0.044 / <0.001** |

- Development runs (training seeds, configuration chosen here; `out/eval/fu2dev_*`):

  | run | seeds | success | clean | false claims |
  |---|---|---|---|---|
  | ref (Follow-up 1 procedure) | 60000–60023, random | 21/24 | 7/24 | 2 |
  | D | 60000–60023, random | 23/24 | 13/24 | 0 |
  | ref | 61000–61023, sd 0.09 | 13/24 | 5/24 | 1 |
  | D | 61000–61023, sd 0.09 | 15/24 | 12/24 | 1 |

  Earlier variants: A had no overshoot (19/24, 9/24, 4 false claims); B added the overshoot (23/24, 8/24, 0); C added
  the 65 % re-grasp (21/24, 13/24, 0).
- **Self-check angle error** (all attempts with a reading, claim − truth): with `verify2` the median |error| is
  2–3°, the largest over-report is +8.9° and none exceeds +15°. With the old `verify` there were 6 such readings on
  random and 11 on fitted, up to +59°. In 34 of the 54 D-random readings, the net's order was swapped and the
  pivot-nearer rule corrected it. The remaining 3 + 0 false claims of D are over-reports of 5–9° at true 65–70°.
  The lever keeps falling back after the check, and the reading itself runs a few degrees high.
- **D trades misses for agreement on random** (32/40 vs 37/40). 5 episodes ended at the 94.5° stop after a push
  (seeds 22, 30, 31, 38, 44), and the check found no lever (no claim). Before, such pushes were usually claimed.
- Mean held-progress (high-water mark while holding): random 69.6° (was 59.4°), fitted 80.1° (was 52.2°). Under the
  strict definition (every pushed degree removed): random 18/40 (was 5/40), fitted 9/20 (was 0/20).
- Cost: wall time per episode 33.8 s random and 42.7 s fitted, against 13.5 s and 23.5 s before. The extra re-grasps
  and the 12-pitch IK screen at each re-grasp account for most of it.

### What was tuned on what (please read)
- All design choices and constants were picked on **training seeds 60000–60023 (random) and 61000–61023
  (domain-randomised sd 0.09)**, with twin ground truth used for diagnosis only. These choices are: the overshoot
  15°, the 65 % re-grasp point, the 20 mm near-servo guard, the pitch grid and the measured ratchet.
- The configuration was frozen before the first held-out run (`fu2_D_fitted`). Ablation V was decided at the same
  time. Nothing was changed after any held-out result.
- **Two exposures to held-out data.** (1) At the start of this follow-up I read the per-episode records of the earlier
  held-out runs `fu_ap2s_random` and `fu_ap2s_fitted`. They gave the "≈70° commanded, then pushed to the stop"
  pattern and the 102°-for-72° claims, which led to the root/tip-swap hypothesis. That hypothesis was then
  confirmed on dev seeds. (2) The first `fu2_D_random` run hung after 5 episodes (seeds 8–12; the pool lost a
  result). I saw those 5 results, stopped my own PIDs, added a stall guard to `eval3.py` (infrastructure only) and
  re-ran all 40 seeds. The procedure was unchanged.
- The `fitted` delta itself was never used in development. Follow-up 1's servo signal was found by looking at fitted
  episodes (see above); that still applies to every row built on it.
- `fitted` is a single joint offset, so its 20 seeds differ only in look-pose jitter, and its gain (13 → 19 of 20)
  is less general than the n suggests. The sd 0.09 dev set (15/24 success, 12/24 clean) is the better estimate of
  robustness to unseen offsets.

### What did not work (honest list)
- **Capping the pitch to keep turning while holding** (`Skills2._arc`, `pitch_cap`). Even with the true hinge as
  pivot (diagnostic), the lever stopped at 41–44° while the gripper kept going. The pinch does not let the lever
  rotate between the pads in the twin. The code is kept but off.
- **Re-estimating the pivot from two lever lines** (`episode3.line_pivot`, `pivot_fix`). It needs a release and a
  re-look from the same look pose, during which the lever falls back 12–14°. Dropped; it was not evaluated held out.
- **Pivot from the held trajectory** (joint tracking residuals). The residual is 5–11 ticks along the whole arc and
  carries no usable information about the hinge. Not pursued.
- **Detecting the jaw on the valve body from the gripper.** The holding signal and the jaw ticks cannot tell it apart
  from a good grasp. The 65 % re-grasp rule avoids the case; it does not detect it.
- **Lag compensation is nearly inactive.** After the first arc the measured angle tends to read 0–6° above the truth,
  so the measured/commanded ratio clips at 1. The overshoot to the end stop is what actually closes the gap.
- **Random-error success did not improve** (33 → 34/40). D's gain there is in clean turns, not in successes. The
  self-check still makes 3 false claims (5–9° over-reports near 70°) and now misses 5 pushed-to-stop episodes.
- **The remaining unclean or failed episodes are mostly first-grasp failures**, unchanged from Follow-up 1: `side`
  blocked or IK-unreachable (seeds 10 and 41 fail with every approach), `empty_grasp`, `target_lost`. Under sd 0.09,
  5 of 24 dev episodes never held anything. None of this follow-up's changes touches the first grasp.
- Overshooting to the end stop is fine for the twin's quarter-turn valve, which has a hard stop at 94.5° and gravity
  holding it past vertical. A real valve with a detent or a soft stop may behave differently; this is untested.
- 3 `fu2_V` episodes ended with the controller rejecting a command (`Rejected('busy')`). They are counted as
  episodes, as before.

### Commands
```
cd dora-control
sim/.venv/bin/python phase3/followup2/diag_turn.py --seed 60000 --policy phase3/weights/approach_policy_ap2.npy --servo-abort --episode episode3 \
    --kw '{"measure_turn":true,"range_regrasp":true,"lag_comp":true,"overcmd":15,"regrasp_frac":0.65,"max_near_shift":0.02}'   # diagnostic trace
sim/.venv/bin/python phase3/followup2/probe_arc_range.py 60000                      # planning-model arc range vs grasp pitch
phase3/followup2/run_dev_D.sh                                                       # dev runs (training seeds)
phase3/followup2/run_evals_fu2.sh   # held out; it hung in fu2_D_random and was stopped -> run_evals_fu2b.sh finished the rest
sim/.venv/bin/python phase3/followup2/summarize3.py phase3/out/eval/fu_ap2s_random.jsonl phase3/out/eval/fu2_V_random.jsonl phase3/out/eval/fu2_D_random.jsonl \
    phase3/out/eval/fu_ap2s_fitted.jsonl phase3/out/eval/fu2_V_fitted.jsonl phase3/out/eval/fu2_D_fitted.jsonl
```
Processes: at most 6 workers at a time. Started PIDs are in `followup2/pids_*.txt`. Only those PIDs were stopped (the
hung pool: 57419, 59215, 59217–59223), never by pattern. The stall guard in `eval3.py` terminates only the worker
processes of its own pool.

## Follow-up 3 (2026-11-06, night): first-grasp failures — diagnosis, two grasp rules, a re-grasp re-look, less wall time

All new code is in `followup3/`. The harness, the twin, `kin.py` and all earlier files, weights and results are unchanged.
The keypoint net, the approach policy (ap2), the servo pre-check threshold and everything in configuration D are reused
as they are; nothing was retrained. New logs: `out/fu3/` (development, training seeds, with per-command diagnostic
traces) and `out/eval/fu3_GC_*.jsonl` (held out). Runs that were broken by my own bugs are kept in `out/fu3/superseded/`
(see "What did not work").

### 1. What the remaining D failures are (held-out logs read, nothing re-run)
`followup3/classify.py` sorts every episode that is not a clean success, using the robot's own per-attempt record
(truth only decides success and clean). Held-out D (`fu2_D_*`), F = failed (< 72°), u = success but not clean:

| category | what the record shows | D random 8–47 (18 non-clean) | D fitted 8–27 (6) |
|---|---|---|---|
| first approach blocked (collision / push) | attempt 1's first grasp ends `blocked`, gripper never held | **7** (23F 41F 22u 30u 31u 40u 44u) | 0 |
| first grasp closed on nothing | `empty_grasp` / `dropped` before any turn | 0 | **5** (9F 13u 14u 18u 26u) |
| large model error ("unreachable") | 7 cm servo correction > 40 mm | 2 (10F 27u) | 0 |
| first grasp, other | servo false abort, then `target_lost` | 1 (20F) | 0 |
| re-grasp failed / pushed | held arc ended (IK), then the ratchet re-grasp failed or pushed the lever | 7 (13F 15u 36u 37u 43u 46u 47u) | 0 |
| held arc stalled | `Stall` while holding | 0 | 1 (24u) |
| fell back after a clean turn | held ≥ 72°, fell back to 69°, claimed (false claim) | 1 (32F) | 0 |

No failure is a perception failure: the first-look keypoint error is 12–22 px in every one of these episodes, and
`nothing_found` never occurs. **First-grasp failures are 15 of 24 non-clean episodes**; the largest single
category is "first approach blocked" (7 random), then "empty first grasp" (5 fitted). The first-look grasp was
the fix target.

### 2. Diagnosis (training seeds only, twin ground truth used only here)
`followup3/diag_first.py` runs D with per-gateway-command truth (valve angle, which arm body touches the valve) and
the end stage of every grasp call, on seeds **62000–62047** (domain-randomised joint error sd 0.06, wider than the
twin's 0.04) and **63000–63047** (sd 0.04). D there: 35/48 and 42/48 successes, 23/48 and 27/48 clean; first-approach
blocked is again the largest category (13 and 10 episodes).

1. **Every blocked first grasp ends in the first 1.3 cm of the insert** (`insert 1/3: tracking error 98–128 ticks`).
   Before that, during the last approach step, the fixed jaw (`gripper_link`) already touches the lever and presses
   it **down** by 2–3.5° onto its lower stop.
2. **Cause: a tilted jaw closing axis.** `grasp_geom` picks the closing axis across the thinnest local extent of the
   observed points. For the near-horizontal `side`/`oblique` approaches it sometimes picks an axis tilted 44–57° from
   horizontal (z component −0.69/−0.84 instead of −0.25/0). Then one jaw sits on top of the lever. This is a robot-side
   quantity (printed in the grasp log line). `followup3/tilt_table.py`, first-look grasps, D:

   | | sd 0.06: blocked / held / other | sd 0.04: blocked / held / other |
   |---|---|---|
   | tilted (\|z\| > 0.6) | **17 / 1 / 2** | **13 / 1 / 1** |
   | level | 6 / 46 / 19 | 5 / 52 / 9 |
3. **The push comes after the block.** When the first grasp of an episode is blocked, the harness `retreat` is a no-op
   (no grasp pose recorded yet). The arm then joint-interpolates from the stalled insert pose to the self-check look
   pose and sweeps the lever up: median 5° / 16°, up to 32° / 42° (sd 0.06 / 0.04). The next approach then meets a
   raised, falling lever (seed 62034: 22° → 42° → 60°, blocked again). This is the "pushed to 20–37° without holding"
   seen in held-out seeds 22, 23, 30, 31, 40, 41, 44.
4. **Re-grasp failures (second category)**: when a re-grasp's first 7 cm servo correction is ≥ 40 mm (view of 15–60
   points: the lever fell back 10–16° while the arm moved to the pregrasp), 0 of 78 such re-grasps held (D, both dev
   sets). Servoing by that 5–6 cm correction drives the arm into the lever or out of IK.

### 3. What was changed (robot signals only) — `followup3/skills3.py`, `episode4.py`, `eval4.py`
`Skills3` subclasses followup2's `Skills2`; `episode4.run_episode` is `episode3.run_episode` with `Skills3` swapped in.
Frozen configuration **GC** (`followup3/config_final.json`) = D plus:

- **`tilt_max` 0.6**: for approaches with tool pitch < 0.9 rad, closing axes whose |z| > 0.6 are not candidates.
  0.6 separates the observed good (−0.48) and bad (−0.69) values on the dev seeds. Signal: the robot's own grasp geometry.
- **`retract`**: if an approach, servo or insert move stalls or is rejected (joint tracking error, the gate), open
  the gripper and back out 5 cm along the incoming direction, starting from the FK of the read joints. Record that pose
  so the episode's retreat continues from there. Signal: joint readings.
- **`regrasp_far_mm` 40**: in the ratchet, if a re-grasp's first 7 cm correction exceeds 40 mm, do not servo by it.
  Back off, look again from the observe distance, and re-grasp once from the fresh view. Signal: the eye-in-hand
  correction. (40 mm is from the D dev traces: 0/78 holds above it.)
- **`fast_range` "coarse"** (wall time): the re-grasp pitch screen evaluates the 0.2-rad grid nearest-first and stops
  at the first pitch whose planned arc covers the whole need. Otherwise it adds the two 0.1-rad neighbours of the best.
  The exact variant (`fast_range: true`, full 0.1 grid, early exit) reproduces D exactly on all 48 dev seeds
  (`dev_F_sd04`).

Profile of one D episode (`followup3/profile_ep.py`): 42 of 48 s were planning-model IK, and 30 s of that was the
re-grasp pitch screen (`plan_arc_range`, 184 IK calls). The extra looks cost about 2 s, so skipping them was not
worth doing.

### 4. Development results (training seeds; every choice above was made here)

| config | sd 0.06, 62000–62047: success | clean | false cl. | wall s | sd 0.04, 63000–63047: success | clean | false cl. | wall s |
|---|---|---|---|---|---|---|---|---|
| D (Follow-up 2) | 35/48 [59–83] | 23/48 [34–62] | 3 | 32.7 | 42/48 [75–94] | 27/48 [42–69] | 1 | 33.2 |
| R: + retract only | 39/48 | 25/48 | 3 | 35.5 | 43/48 | 29/48 | 0 | 38.5 |
| F: + exact fast range only | — | — | — | — | 42/48 (identical to D, 48/48 seeds) | 27/48 | 1 | 30.2 |
| E: + tilt_max + retract + exact fast range | 41/48 | 29/48 | 2 | 30.4 | 46/48 | 33/48 | 0 | 32.2 |
| G: E + re-grasp re-look | 44/48 | 28/48 | 0 | 30.4 | 48/48 | 35/48 | 0 | 29.7 |
| **GC: G with coarse range (frozen)** | **44/48 (92 %) [80–97]** | **29/48 (60 %) [46–73]** | **0** [0–7] | **25.8** [23.1–28.7] | **48/48 (100 %) [93–100]** | **35/48 (73 %) [59–83]** | **0** [0–7] | **25.2** [21.9–28.7] |

With E/GC, first-look grasps with a tilted axis drop to 0. The lever angle at the next grasp after a blocked first grasp
is 0.0° in every case (D: up to 42°). "First approach blocked" falls from 13 → 3 and 10 → 1 episodes. E2 (E re-run
on the final code) reproduced E on 48/48 seeds, so the `turn2` copy in `Skills3` changes nothing when the re-look is off.

### 5. Held-out results (run once, after freezing GC; 95 % Wilson CIs; wall time = mean with 95 % bootstrap CI; p = Fisher exact two-sided vs D)

| method | error, seeds | success ≥ 72° | clean success | false claims | self-check agree | wall s / episode |
|---|---|---|---|---|---|---|
| D (`fu2_D_random`, Follow-up 2) | random, 8–47 | 34/40 (85 %) [71–93] | 22/40 (55 %) [40–69] | 3/40 (8 %) [3–20] | 32/40 | 33.8 [29.6–38.3] |
| **GC (`fu3_GC_random`)** | random, 8–47 | **37/40 (92 %) [80–97]** | **28/40 (70 %) [55–82]** | **1/40 (2 %) [0–13]** | 37/40 | **23.3 [20.8–25.9]** |
| D (`fu2_D_fitted`) | fitted, 8–27 | 19/20 (95 %) [76–99] | 14/20 (70 %) [48–85] | 0/20 [0–16] | 19/20 | 42.7 [39.0–47.2] |
| **GC (`fu3_GC_fitted`)** | fitted, 8–27 | **19/20 (95 %) [76–99]** | **15/20 (75 %) [53–89]** | **0/20 [0–16]** | 20/20 | **34.8 [32.1–37.9]** |

- **None of the held-out differences is significant.** Random: success p = 0.48, clean p = 0.25. Fitted: p = 1.0 for both.
  Pooled over the 60 held-out episodes: success 53 → 56, clean 36 → 43. The dev sets (96 episodes, D → GC: success
  77 → 92, clean 50 → 64, false claims 4 → 0) are larger, but GC was chosen on them.
- Per seed (random): 10 F→clean, 13 F→success, 23 F→clean, 41 F→success; 22, 30, 37, 43, 47 success→clean. **40
  success→F** (−0.01°). 38 clean→success. Seeds 10 and 41, which failed with every earlier approach, now succeed.
  With the level closing axis their first `side` grasp holds: seed 10's 7 cm correction is 8.6 mm, against 54 mm in D,
  because the arm now takes a different wrist roll. So they were tilt failures, not IK limits. I did not foresee this
  and did not tune for it.
- Remaining non-clean GC episodes (random 12, fitted 5): re-grasp failed/pushed 4 + 1, first approach blocked 3 + 0
  (now with no push: 31u, 44u, and 40F), empty first grasp 0 + 3, arc stall 2 + 1, servo false abort 1 (20F), model error
  1 (27u), fell back after a clean turn 1 (32F, the only false claim, the same as in D).
- Wall time drops by about 10 s (random) and 8 s (fitted) per episode. About 4.5 s of that is the coarse range screen
  (dev: G → GC at the same outcomes). The rest comes from fewer failed attempts and re-grasps. Wall time depends on
  machine load; all runs used 6 workers on the same machine.
- LLM calls: 0.

### What was tuned on what (please read)
- **Held-out data seen in this follow-up:** the per-episode records of `fu2_D_random` / `fu2_D_fitted`, read for the
  classification in section 1 (as asked). They were used to pick the target category (first-grasp failures), not to
  set any constant.
- **All mechanisms and constants were chosen on training seeds 62000–62047 (sd 0.06) and 63000–63047 (sd 0.04)**,
  with twin truth used for diagnosis only. That covers `tilt_max` 0.6, the back-out distance (5 cm, copied from
  the harness retreat), the 40 mm re-grasp threshold and the coarse grid. The configuration was written to
  `followup3/config_final.json` before the first held-out episode ran. Held out was run once
  (`followup3/run_heldout.sh`), and nothing was changed afterwards.
- Earlier rows' caveats still apply: Follow-up 1's servo signal was found by looking at fitted episodes, and `fitted`
  is a single joint offset.

### What did not work / caveats (honest list)
- **A bug in the frozen re-look path, found after the held-out run.** If the re-grasp after a re-look *also* shows a
  > 40 mm correction, `far_shift` is meant to become `target_lost` (try the next approach). Instead it escapes and ends
  the attempt. This never happened on the 96 dev episodes. It happened once held out, in **seed 40**, the only
  success → failure regression (D 73.4°, GC −0.01°: after it, the third attempt was blocked). It is left unfixed, because
  fixing it would mean a second held-out run.
- **The held-out gain is not significant** (n = 40 / 20). The dev gain is larger but in-sample.
- **Empty first grasps (fitted: 9F 18u 26u) are not addressed.** The jaws close on nothing after `side` is aborted
  and `oblique` inserts. The holding signal shows it, but I found no robot signal that predicts it before the close.
- **Re-grasps still push.** The re-look turns failed re-grasps into successes but not into clean turns: G vs E on dev
  is clean 28 vs 29 and 35 vs 33. Re-grasp `empty_grasp` is still the most common re-grasp failure (34 of 259 dev
  GC re-grasps).
- **Retract alone (R) helps little** (dev +4/+1 successes, and slower). The gain comes mostly from the tilt rule, which
  also changes the arm configuration (wrist roll) and so the servo corrections. Part of its effect may come from that
  rather than from keeping the jaw off the lever top.
- **The wall-time cut is modest.** The coarse range screen is not identical to the full one, although outcomes on dev
  were the same or one clean episode better. The exact early-exit variant saves only about 3 s, because usually no
  pitch covers the whole remaining angle. Skipping looks was not pursued: they cost about 2 s per episode.
- **My own mistakes during the work (results kept in `out/fu3/superseded/`, not used):**
  1. The first `diag_first.py` wrapper re-raised exceptions incorrectly and turned `Stall` into `RuntimeError`. I
     stopped that run by its recorded PIDs (86178, 86206–86213) and re-ran it after the fix.
  2. The first F/R ablation runs imported a `skills3.py` that lacked `rot`/`register`, so every re-grasp crashed. I
     re-ran them after the fix. The E runs had started earlier and were not affected: E2 reproduces E on 48/48 seeds.
- **Process rule:** at most 6 workers in every run, and only recorded PIDs were stopped (`followup3/pids_*.txt`).
  One exception: a ~15 s single-process profile (`profile_ep`-style, one episode) ran while a 6-worker dev run was
  active, so 7 processes ran briefly.

### Commands
```
cd dora-control
sim/.venv/bin/python phase3/followup3/classify.py phase3/out/eval/fu2_D_random.jsonl phase3/out/eval/fu2_D_fitted.jsonl   # section 1
phase3/followup3/run_diag.sh                                   # D with traces on 62000-62047 (sd 0.06) and 63000-63047 (sd 0.04)
sim/.venv/bin/python phase3/followup3/tilt_table.py phase3/out/fu3/diag_D_sd06.jsonl phase3/out/fu3/diag_D_sd04.jsonl
sim/.venv/bin/python phase3/followup3/analyze_diag.py phase3/out/fu3/diag_D_sd06.jsonl            # per-episode first-grasp traces
sim/.venv/bin/python phase3/followup3/profile_ep.py 63001 episode3 '<D kw json>'                  # wall-time profile
phase3/followup3/run_dev.sh; phase3/followup3/run_dev2.sh      # dev variants (E, G, GC, F, R); the first F/R of run_dev.sh are superseded
phase3/followup3/run_heldout.sh                                # held out, once, frozen config_final.json
sim/.venv/bin/python phase3/followup3/summarize4.py phase3/out/eval/fu2_D_random.jsonl phase3/out/eval/fu3_GC_random.jsonl \
    phase3/out/eval/fu2_D_fitted.jsonl phase3/out/eval/fu3_GC_fitted.jsonl
```
