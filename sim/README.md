# Dora B digital twin (MuJoCo)

The real controller stack (`core.Controller` and the `kin` safety gate/IK) drives a MuJoCo twin of bot B. The HTTP API
matches the bot's gateway, so `bot.py`, `valve_bot.py` and the skills run unchanged with `DORA_SIM` set.

    cd sim && uv venv -p 3.11 .venv && uv pip install -p .venv "mujoco==4.0.1" usd-core numpy scipy trimesh pillow opencv-python-headless huggingface_hub
    .venv/bin/python server.py --scene valve --error fitted        # scenes: valve tabletop faucet empty
    DORA_SIM=http://127.0.0.1:8877 sim/.venv/bin/python bot.py goto B 0.24 0.03 0.20 p=.35   # from dora-control/
    curl localhost:8877/sim/truth      # ground truth: object poses, valve angle, true TCP, gripper contacts
    curl localhost:8877/sim/view.jpg   # third-person view (twin only)

- Arm: official SO-101 URDF (from AISLE). Servos emulate STS3215 position mode (goal speed, ACC ramp, torque on/off,
  jaw stalls on contact).
- Wrist camera: Gemini 335 intrinsics from evidence/, with extrinsic X from valve_calib.json. Validated against
  analytic floor depth to within 1 mm.
- Model error (`--error`): `none` makes the twin's geometry match `kin.py`. `fitted` uses the hidden joint zeros in
  truth_B.json (fit_truth.py, fitted to 46 real wrist RGB-D floor frames; holdout floor-depth error drops from 39.5 mm
  to 11.9 mm). That fit uses floor data only, so it is not the true calibration. `random` draws N(0, 0.04 rad) on
  joints 2-4 per seed. Test skills under `fitted`/`random`, not `none`.
- Props: NVIDIA SimReady assets (CC-BY-4.0), converted with usd2mjcf.py into assets/simready/.
- `--rate 1` (default) for external scripts. `--rate 0` runs as fast as possible but trips the controller's 8 s
  posture rule, because client gaps are measured in wall-clock time.

Calibrated against the recorded real data (2026-11-15; each script prints its real-vs-twin numbers):
- **B's jaws** (`twin.real_jaws`, `jaw_tips.py`, `jaw_check.py`). The two white jaw tips were measured on 84 real wrist
  frames; the twin's fingers are built from those pixels. Tip error: 129 / 203 px for the URDF fingertips, 12 / 12 px
  now (the real tips jitter by 9-12 px IQR). The fingers sit 2.7 cm behind the URDF TCP and close along tcp -y.
  The grasp centre in tcp is (0.002, 0.003, -0.037); the real robot measured (0, 0.003, -0.036) (`valve_run.G`).
  The moving finger rotates about a pivot 8 cm behind its tip. `harness/geom.GRIPPER` uses the same numbers.
- **Base slip** (`fit_base.py`, `base_B.json`, `server.Twin(slip=none|nominal|random|drag)`, default `nominal`).
  The model is fitted to 18 drives and turns with lidar ICP truth from 2026-11-09. Turns reach 0.79 of the odometry.
  Driving yaw is per-segment noise of 12.9 deg/m (random). Same commands, twin vs lidar truth: turn error median
  4.1 -> 1.7 deg (leave-one-out 2.6); translation stays at 1.2 cm, because the odometry was already right on 11-09.
  `drag` replays the 2026-11-06 condition: 0.279 m by odometry gives 0.22 m and +18.5 deg; reversing adds no yaw.
  That condition is fitted to those two numbers only.
- **Elbow sag** (`twin.Sag`, `fit_sag.py`, `sag.json`). The servo closes on its encoder, and the link sits
  torque/K further (K = 4.06 Nm/rad). The elbow's upper limit is the real hard stop (A 3077, B 3076 raw).
  The test is B's plane-calibration frames: the same six views with the elbow on the stop vs holding itself (6.0 deg
  apart). Twin-vs-real gap on the off-stop frames: 6.0 -> 1.8 deg; on the stop frames it stays 0.4 deg.
- **A's body** (`twin.a_body`). The white rounded dora base, sized from B's head-camera view: plate 0.32 m, side pods
  0.26 m (A's measured arm-base height is 0.263 m). The valve measured on A sits on the plate.
- **Room** (`room.py`, `room_B.json`, scene `room`). The office from B's fused lidar map of 2026-11-09: walls, the
  window front (sill 0.145 m, glass, posts, rail), flight cases and furniture, and the floor clutter.
  The twin's simulated lidar is within 10 cm of the real map for 100% of its returns (median 2.2 cm).

Still open:
- The room's heights are guessed by kind.
- The drive-yaw sign under drag is unknown.
- A's own twin (`newbot_twin`) gets the sag and the hard stop, but not slip; its base never moves.

## A twin for the on-robot stack (newbot)

`newbot_twin.py` runs the real on-robot code from `tools/newbot/robot` unchanged on the Mac: `dora_motion.py` (the 50 Hz
daemon, on a fake STS3215 bus), `dora_grasp.py` and `vservo.py`. The camera service (`:8890/snap.npz`) and the
paths (`HOME`, `DORA_TMP`, `DORA_GEOM`) are the only things replaced.

    sim/run_twin.sh [--valve x,y,yaw] [--error random --seed N] [--loose]     # twin + daemon + grasp planner
    sim/.venv/bin/python sim/sweep.py sim/out/newbot DESC=0.030,0.035,0.040 30  # interleave variants, one per attempt
    DORA_DATA=twin python3 judge.py pull A && DORA_DATA=twin python3 judge.py run A
    DORA_DATA=twin python3 judge.py truth A                                    # gold labels from the twin's ground truth
    DORA_DATA=twin python3 judge.py certify A data/twin/A/labels_truth.json
    DORA_DATA=twin python3 gate.py A CANDIDATE BASELINE

Geometry. A's real calibration (`rkin_geom.json`) is not physical for the URDF. Its camera pose in the arm frame is
validated on floor depth, but at the real hover pose its fingers point backwards and up. So the twin keeps A's joint
model and camera pose and puts the jaws where A's wrist camera actually sees them:
- The jaw tips sit at the pixels measured on the real robot, 8 cm in front of the lens.
- At A's 96 real hover poses, that puts them 3.5 cm above the lever, matching the real descents.
- The moving finger slides, coupled to the gripper joint, and touches the fixed finger at raw 2042.

The controller's jaw model (`rkin.G_TCP`) is left as it is, so it is several cm off, as on the real robot. The controller's camera model is the true one plus a 2 deg / 1 cm error.

Loads are scaled per joint to A's recorded loads (`fit_load_A.py`, 172 static samples; j3's sign is flipped).

Ground truth is written every 0.25 s to `dora-loop/twin_truth.jsonl`. It records which finger touches what, the fingertips, the handle pose and the pipe tilt.
