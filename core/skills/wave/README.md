# wave — the reference skill (robot A)

A folded wave that never extends the big arm (reach ≤ 0.11 m < `kin.R_EXT`):
rest → left-front → centre (gripper half-closed) → right-front → rest, 8 s.

- **Demo**: `demo.jsonl`, made by an agent-driven motion recorded by the controller
  (`make_demo.py`, runs on the robot: `python3 remote.py A 'cd ~/codex-dora-control-20261028 &&
  /home/HwHiAiUser/.conda/envs/gosim/bin/python - wave A' < skills/wave/make_demo.py`, then `./b pull A wave`).
- **Replay**: `./b replay A wave speed=0.5`, then `speed=1`.
- **Bias**: `./b bias A y=0.03` then `./b replay A wave speed=1` → the whole path shifts 3 cm left.

Measured on A, 2026-10-28 (`./b cmp`, executed path vs demo):

| run | setpoints | mean err | max err | mean offset (exec − demo) |
|---|---|---|---|---|
| speed 0.5, no residual correction | 685 @ 43 Hz | 16.6 mm | 24.9 mm | (−4.9, −0.5, **−15.1**) mm (gravity sag) |
| speed 0.5 (`run-speed05.jsonl`) | 689 | 5.5 mm | 17.0 mm | (0.5, −0.8, −0.4) mm |
| speed 1.0 | 336 | 8.2 mm | 19.9 mm | (0.8, −0.8, −1.2) mm |
| speed 1.0, bias y=+30 mm (`run-speed1-bias-y30mm.jsonl`) | 281 | 5.8 mm vs demo+bias | 15.4 mm | (1.3, **+28.9**, 0.2) mm |
| speed 0.5, live `bias z=0.025` sent at t≈7 s | 614 | — | — | plateau z 0.124 → 0.147–0.150 m, no rejections |

Servo lag is ≈0.4 s at speed 0.5; max errors are at the turnarounds.
