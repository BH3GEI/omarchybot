# WALL-X API probe

Zero-shot single-frame test of a hosted VLA model (WALL-X API, `franka` embodiment) on twin images.
Result: the predicted motions did not point at the target (about 5 % closer per step); the line was not continued.

- `tools_wall/wall_ping.py`: one request with a twin frame, prints latency and the returned action.
- `tools_wall/wall_targets.py`: per-target and instruction-only requests, compares the predicted motion with the direction to the target.

The API key is read from `WALLX_API_KEY`; nothing is stored.
