# skills/ — one directory per task (WetRobo method)

Each task keeps **its demonstration and its program together**; git history of this
directory is the code exemplar chain (read `git log -p skills/` to see how earlier
skills grew from "replay one demo" into a finished program).

```
skills/<task>/
  demo.jsonl      the demonstration (dora-demo/1, below) — bot-specific raw ticks
  README.md       what the task is, how the demo was made, measured replay results
  program.py      (optional) on-robot program: perceive -> set bias -> replay -> verify
  make_demo.py    (optional) agent-driven motion that produced the demo
  run-*.jsonl     (optional) executed paths recorded during replays (evidence)
```

## Format `dora-demo/1` (JSONL)

Line 1 — header:

| key | meaning |
|---|---|
| `format` | `"dora-demo/1"` |
| `name`, `bot` | demo name; bot it was recorded on (`A`/`B`; raw ticks are per bot) |
| `source` | `teach` (kinesthetic), `record` (any controller-executed motion), `events` (converted 5 Hz state log) |
| `rate` | nominal sample rate, Hz (30 for teach/record, 5 for events) |
| `ranges` | servo EEPROM ranges at record time |
| `meta` | task data, free form: e.g. `object` pose in the arm base frame at demo time, base approach target |

Line 2+ — one sample:

| key | meaning |
|---|---|
| `t` | s since the first sample |
| `raw` | 6 servo positions, ticks, ids 1..6 (measured) |
| `tcp` | gripper TCP xyz, m, arm base frame (kin FK, DELTA-corrected), x fwd, y left, z up |
| `pitch` | tool pitch, rad (+ = pointing down) |
| `grip` | gripper ticks (≈2996 open, ≈2060 closed) |
| `base` | base body velocity [vx, vy, wz] (commanded while a velocity command runs, else 0; measured in `events`) |

Load with `demo.load(path) -> (header, samples)`.
