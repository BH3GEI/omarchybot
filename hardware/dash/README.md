# Dora 实时看板 / live dashboard

Two parts:

- **Robot streamer** (`robot/` -> `~/dora-stream/` on the bot): one Python process that owns the head webcam and the
  wrist Orbbec, listening on the bot's `127.0.0.1:8890` only. Endpoints: `/head.mjpg /wrist.mjpg /depth.mjpg`
  (~5 fps), `/head.jpg /wrist.jpg /depth.jpg` (single frame), `/state.json`, `/snap.npz` (full-res wrist
  `color_bgr` uint8, `depth_mm` uint16, `intrinsics` JSON string, `t`). It never opens servo serial ports.
- **Mac page** (`server.py` + `index.html`): opens `ssh -N -L` tunnels (A -> 127.0.0.1:18891, B -> 127.0.0.1:18892),
  restarts them when they die, and serves http://127.0.0.1:8899 . Stdlib only; password is read from
  `../.robot_ssh_pass` via `remote.py`.

## Robot side (A shown; B the same once it is cleared for use)

    ./deploy_robot.sh A                                           # copy robot/ files to ~/dora-stream
    python3 ../remote.py A '~/dora-stream/start.sh' </dev/null    # start (nohup, log ~/dora-stream/stream.log)
    python3 ../remote.py A '~/dora-stream/stop.sh'  </dev/null    # stop (only the pid in stream.pid)

Knobs (env, set in start.sh if needed): `STREAM_FPS` (5), `STREAM_JPEG_Q` (70), `STREAM_WIDTH` (640, wrist/depth
stream width; snap.npz stays full-res), `NO_HEAD=1`, `NO_WRIST=1`.

Fetching a frame for motion code (on the bot):

    import urllib.request, io, json, numpy as np
    z = np.load(io.BytesIO(urllib.request.urlopen('http://127.0.0.1:8890/snap.npz').read()))
    bgr, depth_mm, K = z['color_bgr'], z['depth_mm'], json.loads(str(z['intrinsics']))

## Mac side

    ./start.sh          # both bots; ./start.sh A for A only. Log: logs/dash.log, tunnel errors: logs/tunnel_*.log
    open http://127.0.0.1:8899
    ./stop.sh           # stops the server and its tunnels

Foreground alternative: `python3 server.py --bots A,B`. Streams are pulled from the bot only while the page is open
(stops ~10 s after the last view), so leaving the server running costs the bots nothing.

## Public access (no Mac needed): frp + Vercel

Path: browser → https://<your-project>.vercel.app (Vercel project `<team>/dora-dash`, function `api/f.js` in region hkg1) → frp `$FRP_HOST:$PORT_A` (A) or `:$PORT_B` (B) → user-level frpc on the robot → keyed streamer port 127.0.0.1:8891.

Robot side:
- The robot runs a second frpc, started by `start.sh` and stopped by `stop.sh`. The system frpc (ssh) is not touched.
- The keyed port serves only single jpg frames and `state.json`. It does not serve MJPEG or `/snap.npz`.

Secrets:
- `dash/.secrets` holds `STREAM_KEY` and `PAGE_KEY`. The file is gitignored.
- On each robot, `~/dora-stream/key` holds the stream key and `~/dora-stream/frpc-stream.toml` holds the frp token.
- On Vercel, `PAGE_KEY` and `STREAM_KEY` are encrypted environment variables.

Commands:
- Redeploy the robots: `dash/deploy_public.sh`.
- Redeploy the page: `cd dash/vercel && vercel deploy --prod --token … --scope bh3geis-projects`, then `vercel alias set <deployment> dora-robots-bh3gei.vercel.app`.

Not yet done: the streamer and frpc do not start on reboot. After a robot reboots, run `python3 remote.py A '~/dora-stream/start.sh' </dev/null` (and the same for B).
