# hub/data: data-flywheel recording layer for dora-control

All of it runs on the robot itself. Venv: `~/.venvs/hub-data`, created by `install.sh`. Deployed copy: `~/dora-control-hub-data`, pushed by `./deploy.sh A|B`. Recordings go to `~/dora-data/`.

## Pieces

| file | role |
|---|---|
| `recorder.py` | Records every wired input verbatim, using dora-hub **`dora-parquet-recorder`** (imported, not forked). Adds episodes, 10-min segments (zstd-compacted when they close), idle marks (controller waiting on the LLM agent), and automatic and manual labels. Emits `segment` for the video node. |
| `video.py` | Camera frames (JPEG, or raw bgr8/rgb8) are encoded as they arrive into H.264 fragmented MP4, one file per segment, plus `frames.csv` (frame number and receive time). This replaces dora-hub `video-encoder`. |
| `ctl.py` | Loopback UDP control: `episode --task`, `end`, `label failure\|correction\|success --note --ago --span`, `mark llm_wait start\|stop`, `task`. |
| `replay.py` | Plays an episode back into a dataflow with the same output ids, payloads and timing. `SPEED` sets the playback rate and `SKIP_IDLE=1` cuts the idle spans. This replaces dora-hub `replay-client`. |
| `check_replay.py` | Sink for the replay demo. Checks counts, byte-identity, JPEG decoding and timing error. |
| `export_lerobot.py` | Offline conversion of episodes to a LeRobot v3 dataset, written through lerobot 0.4.4's own `LeRobotDataset` API. |
| `synth.py`, `flow_test.yml` | Standalone test with synthetic dora-control topics: 30 Hz state, commands, and 30 Hz JPEG frames built from real robot camera stills in `seed/`. |
| `flow_replay.yml` | Replay demo flow (replay feeding check). |
| `attach.yml` | The nodes to append to dora-control `flow.yml`. |
| `measure.py` | Per-node CPU, RSS and disk-per-hour for a flow run. |
| `py` | Wrapper script. dora canonicalizes a symlinked `path:`, so pointing straight at `~/.venvs/hub-data/bin/python` would run the bare conda interpreter without the venv's packages. |

## On-disk layout

```
~/dora-data/<YYYYmmddTHHMMSS>_<robot>_eNNNN/
  episode.json        id, robot, task, start/end, status, segments, message counts
  events.jsonl        line-flushed: episode/segment boundaries, idle_start/idle_end [t0_ns,t1_ns),
                      llm_wait_start/stop, label {failed|cancelled|rejected|fault (auto), failure|correction|... (manual)}
  seg_0000/ state.parquet command.parquet   hub recorder rows: timestamp, data (raw payload bytes), metadata (JSON incl. t_ns)
            image.mp4 image.frames.csv        H.264 fMP4 (decodable even after a crash); frame,t_ns,pts_ms
```

## Integrate with dora-control

Append the contents of `attach.yml` under `nodes:` in `flow.yml`. No existing node changes. `dora validate` passes on A with the adora 1.0.0-rc.4 CLI.

Starting and ending episodes, and labelling, are done from the agent or operator side on the bot:

```
~/.venvs/hub-data/bin/python ~/dora-control-hub-data/ctl.py episode --task "pick the duck"
~/.venvs/hub-data/bin/python ~/dora-control-hub-data/ctl.py mark llm_wait start   # ... stop
~/.venvs/hub-data/bin/python ~/dora-control-hub-data/ctl.py label failure --note "missed grasp" --ago 2 --span 5
```

## Replay and LeRobot export

```
dora run flow_replay.yml                        # EPISODE=latest|<dir>, SPEED, SKIP_IDLE
python export_lerobot.py ~/dora-data/<ep> [...] --root ~/lerobot-data/A-flywheel --repo-id dora/A-flywheel --cut-idle --verify
```

## Measured on robot A (2026-10-29)

These numbers come from the synthetic flow at 30 Hz state and 30 Hz 640x480 JPEG camera, running alongside A's mapping stack.

**CPU** (10-minute run, `measure.py`), as % of one of 4 cores:

| node | CPU | peak RSS |
|---|---|---|
| `recorder.py` | 3.5 % | 148 MB |
| `video.py` (JPEG decode + x264 veryfast, CRF 28) | 43.9 % | 212 MB |

- Frames: 18139 of 18139 encoded, 0 dropped.
- The `synth.py` frame generator used another 71 %. It only exists in the test.

**Disk**, with state rows compacted to zstd when each segment closes:

| part | MB/h |
|---|---|
| video (~190 kb/s) | ≈ 89 |
| state | ≈ 8 |
| frames.csv | ≈ 3 |
| **total** | **≈ 100 (≈ 2.4 GB per 24 h)** |

Without compaction, state is ≈ 265 MB/h. A real camera with more motion and noise will raise the video share, probably to 0.5–1.5 Mb/s, which is 0.2–0.7 GB/h.

**Replay** (`flow_replay.yml`) of a 124 s episode:

- Counts: state 3747/3747, command 52/52, image 3744/3744.
- state and command payloads are byte-identical to the recording.
- Timing error between consecutive messages: median 1.9 ms, p95 4.3 ms.
- With `SKIP_IDLE=1`, 66.3 s of idle time was cut and playback took 57 s.

**LeRobot export:**

- 2 synthetic episodes, cut at idle spans, became 15 LeRobot v3 episodes with 2791 frames. Export took 138 s.
- `LeRobotDataset(...)` loads the result. Each sample has image (3,480,640), state (18,) and action (18,).
