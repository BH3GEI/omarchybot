# dora ecosystem evaluation for the Dora bots

Date: 2026-10-28. Scope: what from the dora ecosystem (dora-moveit2, dora-hub nodes, DORA_NAV, dora
multi-machine) is worth integrating on the bots. All compute runs on the robots (Orange Pi AI Pro 20T).
The Mac does nothing but forward SSH.

**Where the numbers come from:** the dora-moveit2 and MuJoCo numbers were measured on **B** at about
03:20-03:40, before B was reserved for the valve task. Everything after that was measured on **A**:
pytorch-kinematics, CPU GEMM and FunASR. Both bots run the same hardware and image. The benchmarks
ran at `nice 19` while A was live-mapping (`explorer.py` held about 1 core). Torch ran with 2 threads.
Treat these numbers as an upper bound on latency under realistic load, not as a best case. The
benchmark scripts are in `~/hub-eval/` on each bot, and the venv is `~/.venvs/hub-eval` (Python 3.11
from the `adora` conda env, CPU torch 2.15). Nothing else on the bots was changed.

## 0. Platform facts that drive every recommendation

| Item | Finding |
|---|---|
| CPU | 4x aarch64 cores (asimd, sve, no bf16). The user session's affinity mask is `7`, so **3 cores are usable**. Load average sits at about 17-19 even when idle, because of Ascend driver kernel threads in D-state. That is not real CPU use. |
| RAM | 23.6 GiB (about 21 GiB available). No swap. |
| NPU | Ascend 310B1, CANN runtime 7.0 (toolkit 7.1.0.3.220), `npu-smi` reports Health=Alarm, 7.4 GB "memory used" (shared with system RAM). Only ATC-compiled `.om` samples are present (ResNet50, etc.). There is **no torch_npu**, and torch_npu does not support 310B. To use the NPU you convert models with ATC (ONNX to OM) and run them through pyACL / ais_bench. HF transformers models cannot use it directly. |
| dora | `~/.conda/envs/adora`: dora-cli **1.0.0-rc.4** with matching Python `dora-rs 1.0.0rc4`. Upstream releases are v1.0.0 (09-02), v1.0.1 (09-03) and **v1.1.0 (10-07)**. |
| Network | GitHub `git clone` over TLS from the bots failed (GnuTLS -110). PyPI and download.pytorch.org work at 1-4 MB/s, sometimes dropping to 40 kB/s. Plan for vendoring and pre-caching. |
| Audio | **None.** `arecord -l` / `aplay -l` report "no soundcards" on both bots, and `/proc/asound/cards` is empty. `lsusb` shows no audio-class device: the head webcams (Sunplus SPCA2281 / "JYU2C-2083") expose video only. The kernel has `CONFIG_SND_USB_AUDIO=y` built in, so **any plug-in USB mic/speaker (or a USB speakerphone) will work with no driver work**. |
| Lidar | The nav stack's docs say "MS200", but the node `ms200` actually runs `ydlidar_tmini_dora_node` (YDLIDAR T-mini, 450 pts at 10 Hz). Mapping masks **133-297 deg** (about 45 % of the FOV) because the mast and arm block it. |
| Footprint | Global planner footprint is 0.37 x 0.65 m (`FOOTPRINT_HALF_LENGTH 0.185`, `HALF_WIDTH 0.325`), `LIDAR_X 0.14`. Map resolution 0.05 m. Inflation is 8 cells (0.40 m). |

## 1. dora-moveit2 (github.com/dora-rs/dora-moveit2)

- **What it is:** a "MoveIt-style" pure-Python library. It has a MoveGroup API, multi-start DLS IK,
  RRT / RRT-Connect, a planning-scene node, a quintic trajectory executor and a MuJoCo sim node. Its
  only dependencies are numpy, scipy and pyarrow. Despite the name it has **no OMPL and no ROS**.
- **Maturity:** 3 stars, 67 commits, created 2026-02, **last push 2026-06-09**. It was a course/demo
  repo (`course-script/` with a .pptx). The examples are UR5e, GEN72, reBot, LeKiwi (SO-100 on a kiwi
  base!) and an SO-101 "config-tier proof".
- **dora compatibility:** it declares `dora-rs >= 0.3.0`. The nodes use only `Node()`, `next()` and
  `send_output`, so it installs and imports under 1.0.0rc4 (verified on B). It should also work on
  1.0.1 / 1.1.0.
- **aarch64:** pure Python, so there is no build. Installed and ran on B.
- **Measured on B:** I ran the planner core with the repo's `move_group_demo.config.so101` and no
  dataflow (`bench_moveit.py`).
  - I placed a 2 x 2 x 2 m box over the whole workspace. `is_state_valid()` still returns **True**, and
    **20/20 random RRT-Connect plans "succeed" straight through it** (median 3.1 ms).
  - The cause is in the source. `OMPLPlanner.is_state_valid()` is `return True  # Temporarily disable
    all collision checking`, and the start/goal check is `if False:`. Both have been like that since
    the 2026-02 library split.
  - The FK used for collision (`SimpleFK`) is a hard-coded **GEN72** approximation. Robot collision
    geometry is one sphere per link.
  - The SO-101 config's `LINK_TRANSFORMS` are marked "placeholders". There is no URDF loader.
  - There is **no base-placement / reachability** functionality anywhere.
- **Can it plan for the SO-101 + deck/floor/obstacles?** Not as shipped. Making it work would mean
  re-implementing FK from the URDF, the collision model and the validity checks. At that point nothing
  of dora-moveit2 is left except the MoveGroup message shapes.
- **Recommendation: do not adopt.** Borrow ideas only: the MoveGroup-like API surface and the
  quintic executor. Build our own "geometric twin" on MuJoCo (section 2), which already does real
  mesh collision on the bot at sub-millisecond cost per state.

## 2. MuJoCo / kinematics nodes (dora-hub `dora-mujoco`, `mujoco-client`, `dora-pytorch-kinematics`)

**Hub nodes as packaged:**

| Node | Status | Verdict |
|---|---|---|
| `dora-mujoco` | Last real change 2026-06-15 ("un-break"). The rest is bulk hub migration. It **always opens `mujoco.viewer.launch_passive`**, so it needs a display and does not run headless over SSH. Loads models via `robot_descriptions`. | Don't use the node. Use the `mujoco` library directly. |
| `mujoco-client` | Pins **`dora-rs == 0.3.5`** and `mujoco ~= 3.1.6`. Viewer plus EGL rendering. | Incompatible with 1.0.x. Skip. |
| `dora-pytorch-kinematics` | Wraps `pytorch-kinematics` (FK, IK, Jacobian over Arrow). Needs torch, mujoco and robot-descriptions. | Works, but it duplicates `kin.py` (AISLE URDF chain + DLS IK) and costs about 700 MB of torch. Low value for the SO-101. See the numbers below. |

**MuJoCo as the rehearsal engine: measured on B (`bench_mujoco.py`, MuJoCo 3.17.0 aarch64 wheel, 1 thread)**

The scene is the official SO-101 MJCF (from dora-moveit2's `so101_pickplace.xml`, the same
TheRobotStudio model) with every link mesh made collidable (convex hulls). On top of that it adds a
deck disc, a chassis cylinder, a mast box, a floor plane 0.25 m below the arm base and a valve
(pipe + handle) on the floor. The deck height, mast size and arm offset are **assumptions**. Replace
them with measured values from `calib/B.json` (`floor_z_at_pan_axis`) and a tape measure.

| Metric | Value |
|---|---|
| Model compile/load | 1.25 s |
| Kinematic collision check (set q, `mj_kinematics`, `mj_collision`, filter) | **0.42 ms/state**, about 2,400 states/s |
| Random configurations in collision (self, deck, mast, floor) | 20 % |
| Rehearse a 3 s joint trajectory at 100 Hz (300 states) | **55 ms** |
| Dynamic sim, position servos, 3 s trajectory (dt 2 ms) | 0.28 s wall, about **11x real time** with mesh contacts; about 50x with contacts disabled |
| Base-placement search (section 3c): 540 candidate (r, bearing, yaw) poses, IK + collision each | **26 ms/candidate**, 14 s total, 180 feasible. The feasible stand-off from the valve is 0.20-0.28 m with this deck geometry. |

There was a caveat in the dynamic run. With naive "all visual meshes collide", the shoulder mesh
rubbed the deck, so pan tracking error ended at 0.56 rad. The dynamic sim needs a proper collision
model (capsules per link plus `<exclude>` pairs). The *kinematic* check avoids the problem by
excluding contacts that are present at known-good poses.

**Conclusion:** MuJoCo on the bot is fast enough to rehearse every motion before it runs. Use kinematic
sweeps, which take tens of ms per trajectory, as the gate. Optionally add a 10x real-time dynamic
replay for contact-sensitive moves such as turning the valve. MuJoCo is a 25 MB wheel with no torch
and no GPU.

**pytorch-kinematics on A** (`bench_torch.py`, AISLE `so101.urdf` to `gripper_frame_link`, 2 threads):
see the table in section 7. Single FK takes 1.6 ms and a Jacobian takes 5.5 ms, while MuJoCo does kinematics *plus* full mesh collision in 0.42 ms. Batched FK for 1,000 configurations takes 46 ms (46 µs each).
It is only interesting for batched (1,000+) FK, which MuJoCo/numpy also handle.

**Recommendation:** build `twin` (a dora node, Python, `mujoco` only) that loads the bot's MJCF
(SO-101 + measured deck/mast/base) plus a world layer (floor, lidar map occupancy and obstacle
primitives from perception). It serves:
1. `check(q_traj)`, which returns the first colliding index and the min distance.
2. `ik(target, constraints)`.
3. `place_base(target)` (section 3c).

`kin.py`'s safety rules (joint limits, Z_MIN, speed caps) stay the authoritative last gate in the
controller, and the twin is the planner-side gate before them.

## 3. Navigation: DORA_NAV vs the vendor stack

### 3a. DORA_NAV (github.com/dora-rs/DORA_NAV)
- C++ "integrated navigation" for **3D lidar** (Livox / RoboSense). It has `hdl_graph_slam`, NDT
  mapping, lightning-lm, hdl_localization, A*, DWA, pure pursuit, Ranger/Mick chassis drivers, rerun
  viz and a MuJoCo sim bridge (v0.2.0).
- 24 stars, last push 2026-09-28 (sensor msgs; MuJoCo sim on 08-12). Documented targets are x86,
  Orin, Ascend **310P on openEuler**, RK3588 / OpenHarmony.
- Built against the **dora 0.5.0 C API** (`libdora_node_api_c.a` from the v0.5.0 tag). It needs PCL,
  g2o, ndt_omp, Livox-SDK2, Arrow-from-source and rerun C++. That is a heavy build on a 3-core board,
  and the API is not 1.0.x.
- **It has no 2D-laser SLAM path and no kiwi/omni chassis.** Nothing in it consumes a T-mini LaserScan.

### 3b. Vendor stack `~/adora_nano_dora_navigation` (already on both bots)
- Pure dora with the same dora 1.0.0-rc.4. It runs T-mini LaserScan and Feetech kiwi odometry into
  Karto (slam_toolbox core, mapping + localization against a saved pose graph), then Boost.Graph A* on
  the PGM, then a Nav2 RPP port, then a supervisor and velocity smoother into the chassis.
- It is in active use: A is building `room_20261028` now. It also has tooling for finalize_map,
  quality reports, check_ready and stop_all.
- **Costmap:**
  - The global planner builds an internal grid from the PGM. It inflates by `INFLATION_RADIUS_CELLS`
    (8 = 0.40 m), adds a clearance cost (`CLEARANCE_COST_RADIUS_M 0.2`, weight 3) and adds dynamic
    obstacles from the live scan (0.40 m inflation, 10 s retention).
  - RPP keeps its own local costmap (`COSTMAP_SIZE_*`, `OBSTACLE_INFLATION_M`).
  - **Neither is published as a dora output.** Only `path` comes out.
  - The global planner also **snaps a start/goal inside inflation to the nearest free cell within 8
    cells**. That is fine for "go to the room", but **dangerous for precise base placement**: a goal
    0.25 m from a valve would silently move up to 0.4 m away.
- `docs/` (OPERATIONS.md, COMPONENTS.md) is referenced by the README but **is missing on the bots**.

**Recommendation:** keep the vendor stack for mapping, localization and point-to-point navigation.
DORA_NAV does not fit our sensors and is not on dora 1.x. Changes needed:
1. Add a precise final approach. Navigate to a pre-pose about 0.5 m out, then do a short
   holonomic (kiwi) servo on the base to the placement pose, using CorrectedPose plus the lidar, at
   low speed. Alternatively, run the final leg with `MAX_NEAREST_FREE_RADIUS_CELLS=0` and a smaller
   inflation so a goal is rejected rather than moved.
2. Compute our own costmap for base placement from the saved PGM (`scipy.ndimage.distance_transform_edt`
   on the occupied mask, footprint-aware), fused with the live scan. This is about 30 lines and is
   cheap.

### 3c. Base-pose planning (owner's step 2)

There is no ecosystem component for this. The twin does it as follows:
1. **Candidates:** sample (x, y, yaw) on rings 0.15-0.6 m around the target. Yaw faces the target
   within ±40°, and the kiwi base lets any yaw be reached.
2. **Base feasibility:** reject candidates whose footprint (0.37 x 0.65 rectangle) hits the costmap
   (distance transform), or that are in unknown space.
3. **Arm feasibility:** run IK in the twin (tool-down approach 3 cm above the handle, then the turn
   motion). Reject on joint-limit, self/deck/mast/floor/valve collision, or `kin.py` workspace rules.
4. **Score:** clearance + manipulability + distance from the robot's current pose. Plan the turn
   trajectory and rehearse it. Only then send the nav goal (pre-pose, then precise approach).

The prototype in `bench_mujoco.py` ran steps 1, 3 and part of 4 at 26 ms/candidate on the bot (540
candidates in 14 s). Prune to a coarser ring, or exit at the first good candidate, to get under 2 s.

## 4. Voice (dora-microphone, dora-vad, dora-funasr, dora-distil-whisper, dora-kokoro-tts, dora-pyaudio)

**Hardware:** neither bot has any capture or playback device (see section 0). Nothing voice-related
can run live until a USB mic (and a speaker for TTS) is attached. Because snd-usb-audio is built in,
it would work on plug-in.

Node review (all last touched 2026-06-16 by the hub migration, so maintenance-only):

| Node | Deps / notes | On-bot verdict |
|---|---|---|
| `dora-microphone` | `sounddevice`, **numpy < 2** (the `adora` env has numpy 2.4.6, so it needs its own env), int16 to float32 chunks every 100 ms | OK once a mic exists. Use an isolated venv. |
| `dora-pyaudio` | PyAudio (needs `portaudio19-dev` to build on aarch64), playback | OK for TTS output. |
| `dora-vad` | silero-vad (torch), numpy < 2. Re-runs `get_speech_timestamps` over a growing 10 s window. | Probably fine on CPU: silero is a roughly 2 MB model. I did not measure it, because silero-vad was not installed on A. Keep it. |
| `dora-funasr` | `funasr` + torch + torchaudio. Loads **paraformer-zh + ct-punc** offline (the streaming chunk params are defined but unused). | **Best Chinese ASR option.** Numbers are below and in section 7. |
| `dora-distil-whisper` | transformers, torch ≥ 2.7, modelscope. English-centric distil models (whisper-large-v3-turbo for zh). | Too heavy for 3 CPU cores. Turbo is about 800M params. Skip. |
| `dora-kokoro-tts` | kokoro 82M + misaki[zh] + spaCy en_core_web_sm | Plausible on CPU (82M params). Needs a speaker. Second priority. |

**FunASR latency, measured on A:** CPU, 2 threads, nice 19. The inputs are the models' bundled
Chinese examples, because there is no microphone.

| Model | Load (cached) | RSS | 4.5-5.6 s utterance | 2.5 s command | RTF | Output |
|---|---|---|---|---|---|---|
| `paraformer-zh` + `fsmn-vad` + `ct-punc` (= dora-funasr) | 137 s | 3.2 GB | 12.9 s | 10.4 s | **2.8** | "欢迎大家来到么哒社区进行体验。" (correct) |
| `SenseVoiceSmall` (234M, non-autoregressive, includes language ID and emotion tags) | 13 s | 1.7 GB | 14.8 s | 7.9 s | **2.6** | "开饭时间早上九点至下午五点" (correct) |

**These numbers are contended.** While they ran, *other* processes on A used 180-240 % CPU: a
`python` at about 130 % and a `rustc` build at about 75 % from other agents, on top of
`explorer.py`. That leaves under 1 of the 3 usable cores for a nice-19 job. The GEMM number (16.6
GFLOPS) was taken under the same contention. Even with the generous assumption of a 3-4x speed-up
on an idle bot, the RTF is about 0.7-1.0, so a 2-3 s spoken command takes **about 2-3 s to
transcribe on the CPU**. That is usable for occasional commands, but not for conversation. It must
not share cores with nav/SLAM: Karto and the planners need their core. Re-measure on an idle bot
before committing to a model. To get it faster, export SenseVoiceSmall to ONNX and run it via
ATC/OM on the NPU (FunASR ships an ONNX export). SenseVoiceSmall is the better pick: it loads 10x
faster, uses half the RAM and is non-autoregressive.

**Recommendation:** buy one USB speakerphone per bot (mic + speaker, hardware AEC). Then run
`dora-microphone`, `dora-vad`, `dora-funasr` (or SenseVoiceSmall) and a text intent node in an
isolated `voice` venv. TTS through kokoro or pyaudio is phase 2. Voice is useful mostly for
"operator says: go turn valve 3". It is not on the critical path for nav/manipulation.

## 5. Multi-machine dataflows and fleet bidding

**What rc.4 has (verified in `~/dora-main/docs/distributed-deployment.md` and `dora --help` on A):**
- One coordinator (WebSocket :6013) and one daemon per machine. `dora cluster up/status/down/install`
  manages daemons over SSH from a `cluster.yml`.
- Nodes are placed with `_unstable_deploy: {machine: <id>}` or `labels`, and binaries are distributed
  with `_unstable_deploy.distribute`.
- Cross-machine messages travel over **Zenoh** between daemons. If multicast is missing, set
  `zenoh_peer` (rendezvous); `--zenoh-listen <IP>` covers multi-homed hosts. Auto-recovery re-spawns
  nodes when a daemon reconnects.
- v1.1.0 adds: loopback listeners reported for same-host daemons, a link probe that names unreachable
  daemons, bounded zenoh timeouts, `startup_timeout`, backpressure-correct routing, and C++
  `NodeRestarted`. It is wire-compatible in both upgrade orders for coordinator and daemon. Still,
  **keep every bot on one dora version.**

**How this relates to bidding:**
- A dora multi-machine dataflow is **one centrally-launched graph with a single coordinator**. It is
  the right tool when one *task* must span machines. One example is "A's lidar node feeds a planner on
  B". Another is a fixed two-robot cooperative pipeline.
- It is the wrong tool for a 9-bot fleet that bids on tasks. Losing the coordinator stalls the
  dataflow, every node is declared up front (`dora node add` / dynamic topology is still being
  planned), and a fleet needs bots to join, leave and fail independently.
- **Recommendation:** each bot runs its **own local dataflow** under its own `dora run` /
  coordinator. Safety-critical loops (nav supervisor, arm controller) must never depend on another
  machine. Fleet coordination is a separate layer: one `fleet` node per bot speaks **Zenoh peer mode
  directly**, using `eclipse-zenoh` Python on its own key space such as `fleet/<bot>/state`,
  `fleet/tasks/<id>/bid` and `fleet/tasks/<id>/award`. It does auction/bidding (cost = nav distance
  from the costmap + base-placement feasibility from the twin + battery) and bridges awarded tasks into
  the local dataflow as dora inputs.
- Do not share dora's internal Zenoh session or key space. Pin a Zenoh version and use peer mode
  with a `connect` list so multicast does not matter.
- Use `dora cluster` only for ad-hoc A+B experiments (for example a debug viewer node on one bot).

## 6. Other dora-hub nodes

| Node | On-bot feasibility | Verdict |
|---|---|---|
| `dora-record` (Rust, Parquet) / built-in `dora record` + `dora replay` (rc.4 CLI) | Trivial cost. | **Adopt now.** Log every valve attempt (scan, pose, q, images) for the later world-model work. |
| `dora-rerun` (Rust) | The bot logs, and a viewer connects remotely. | Useful for debugging the twin (URDF + map + plan). A rerun viewer only displays, it does no compute. Medium priority. |
| `dora-object-to-pose` (Rust) | Boxes/masks + depth to 3D poses. Cheap. | Useful on B with the Gemini 335 to place the valve in the twin. |
| `dora-rustypot` (Rust, Feetech STS3215) | Cheap. | **Don't use** for the arm. Our `hardware.py` reads EEPROM ranges and enforces `kin.py` safety. A second servo writer is a safety hazard. |
| `dora-pyorbbecksdk` | Python, numpy ≥ 2 OK | B already runs its own Orbbec capture. Not needed. |
| `dora-yolo` (ultralytics) | CPU estimate from the 16.6 GFLOPS GEMM: YOLOv8n at 640 is about 9 GFLOP, so roughly 1-2 FPS (not measured). The NPU path needs an ONNX-to-OM conversion and is not part of the node. | Use only via an OM-converted model on the NPU (custom node). The hub node as-is is CPU-only. |
| `dora-vggt` (VGGT-1B) | About 1.3B params, a DINO ViT-L backbone over N frames. At the **16.6 GFLOPS** fp32 GEMM measured on A (2 threads), a single 518 px frame is about 1-2 TFLOP, so roughly **1-2 minutes per frame**, before counting the 5 GB fp32 weights. No NPU path (torch only). | Infeasible on-bot. |
| `dora-cotracker` (CoTracker3, ~25M params, sliding windows of 8-16 frames) | Several seconds per window on CPU. | Not real-time on-bot. Skip. |
| `dora-internvl` / `dora-qwen2-5-vl` | Need torch ≥ 2.7 + transformers. Qwen2.5-VL-3B in fp32 is about 12 GB, and CPU decode is memory-bandwidth bound. A measured about **3.2 GB/s** on a single-pass tensor read (2 threads). The CPU has no bf16 and torch has no int8 path for it, so the estimate is about **3-4 s per token**, plus a vision prefill of several hundred GFLOP (**~1 min per image** at 16.6 GFLOPS). InternVL2-1B is about 3-4x faster but still multi-second. There is no torch_npu for 310B. | **Not usable on-bot as packaged.** On-bot VLM means an LLM port to the 310B NPU (ATC / MindIE-style OM export, small model ≤ 2B, INT8). That is its own project. Note: the current `meter_config.yaml` points at a **PC VLM server** (`<pc-vlm-host>:8789`), which conflicts with the "all compute on robots" rule. |
| `dora-sam2` (hiera-large) | Seconds per image on CPU. | Skip. |
| `dora-policy-inference` (LeRobot) | Depends on the policy. ACT-small on CPU is plausible. | Later, for learned skills. |
| `dora-mcp-server` | Exposes dataflow I/O as MCP tools over HTTP. | Interesting for the agent interface (instead of the custom gateway). Low priority. |

## 7. Raw numbers measured on A (CPU, 2 torch threads, nice 19, while mapping)

| Benchmark | Result |
|---|---|
| pytorch-kinematics 0.10.0, AISLE `so101.urdf` to `gripper_frame_link` (5 DOF) | FK single 1.61 ms. FK batch 1,000: 45.8 ms. Jacobian 5.53 ms |
| torch 2.15.0+cpu fp32 GEMM 2048² | 16.6 GFLOPS (contended, see section 4) |
| Single-pass 1 GB tensor read | 3.2 GB/s |
| FunASR paraformer-zh+vad+punc | RTF 2.8, 12.9 s per 4.5 s clip, 3.2 GB RSS |
| FunASR SenseVoiceSmall | RTF 2.6, 7.9 s per 2.5 s clip, 1.7 GB RSS |

Measured on B before it was reserved (MuJoCo / dora-moveit2): see sections 1 and 2.

Install notes:
- PyPI's aarch64 `torch` wheel pulls **CUDA 13 / cuDNN wheels (GBs)**. Always install torch from
  `https://download.pytorch.org/whl/cpu`, and pin `torch==X+cpu` as a constraint for later installs.
  Otherwise `pytorch-kinematics` or `funasr` will re-resolve to the CUDA build.
- ModelScope downloads ran at 1-3 MB/s: paraformer-zh plus extras was 1.1 GB+, about 10 min.
- Artifacts left on the bots (all removable): `~/.venvs/hub-eval` (A and B), `~/hub-eval/` (scripts,
  logs, `dora-moveit2` source and the generated `so101_deck_scene.xml` on B), and
  `~/.cache/modelscope` (about 2 GB on A, about 1.7 GB partial on B).

## 8. Prioritized integration plan

**P0: this week (geometric twin, unblocks the valve task):**
1. Measure the robot geometry: deck height above the floor (use `calib/B.json floor_z_at_pan_axis`
   once B's calibration lands), arm-base offset on the deck, mast box, chassis footprint (the planner
   says 0.37 x 0.65) and the lidar position.
2. `twin/robot.xml`: the SO-101 MJCF from TheRobotStudio (as in dora-moveit2) with **capsule collision
   geoms per link**, plus deck, chassis and mast. Add `<exclude>` pairs and check against AISLE's
   `so101.urdf` (FK agreement < 2 mm with `kin.py`).
3. `twin` dora node (Python + `mujoco` in its own venv, about 25 MB): `check_traj`, `ik`, `place_base`.
   Gate: the arm controller only accepts trajectories carrying a twin-check token, and `kin.py` limits
   remain the final hard gate. Expected cost is about 50 ms per trajectory and under 2 s per placement
   query.
4. Costmap: a distance transform of the saved PGM plus the live scan, and footprint-aware candidate
   filtering.

**P1: next (navigation integration):**
5. A precise final-approach mode for the vendor stack: a pre-pose via A*/RPP, then a slow holonomic
   servo to the placement pose. Never let the goal-snapping move a placement goal.
6. `dora record` every nav and valve episode, and `dora-rerun` for debugging the twin, map and plan.
7. Restore the vendor `docs/` (OPERATIONS.md, COMPONENTS.md) from the vendor and pin the stack's
   version.

**P2: later:**
8. dora upgrade to **1.1.0** on all bots together: better cross-daemon diagnostics, backpressure
   fixes, and `startup_timeout`. Rebuild the vendor C/C++ nodes against the matching node API.
9. Fleet layer: a per-bot `fleet` node over Zenoh peer mode doing task auctions. Bid cost = A* path
   cost + twin `place_base` feasibility. Keep dataflows per-bot.
10. Voice: buy USB speakerphones, then microphone + VAD + FunASR (paraformer-zh or SenseVoiceSmall) in
    a separate venv. Add kokoro TTS after that.
11. Perception on the NPU: port detectors to OM via ATC (YOLO-class first). A VLM on the NPU is a
    research item. Drop the dependency on the PC VLM server.

**Not adopting:** dora-moveit2 (collision checking is disabled, its FK is GEN72-specific, and it has
no base placement), DORA_NAV (built for 3D lidar on dora 0.5, with no 2D or kiwi support),
`mujoco-client` (pins dora 0.3.5), the hub `dora-mujoco` node (viewer-only), `dora-rustypot` (would
be a second servo writer), and the hub VLM/VGGT/CoTracker/SAM2 nodes (CPU-infeasible).
