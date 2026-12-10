# 实机实时画面看板（`hardware/dash/`）

由机载采集端与本地汇总页两部分组成：

- **机器人推流端（`robot/` → 机器人本机 `~/dora-stream/`）**：单个 Python 进程独占头部 USB 相机与腕部 Orbbec RGB-D，只监听本机 `127.0.0.1:8890`，不打开任何舵机串口。提供：
  - `/head.mjpg`、`/wrist.mjpg`、`/depth.mjpg`（约 5 fps MJPEG 流）
  - `/head.jpg`、`/wrist.jpg`、`/depth.jpg`（单帧图像）
  - `/state.json`
  - `/snap.npz`（腕部全分辨率 `color_bgr` uint8、`depth_mm` uint16、`intrinsics` JSON 字符串与时间戳 `t`）
- **本地汇总页（`server.py` + `index.html`）**：仅用 Python 标准库，通过 `ssh -N -L` 隧道把两台机器的 8890 端口转发到本地（A → `127.0.0.1:18891`，B → `127.0.0.1:18892`），断连自动重拉，并在 `http://127.0.0.1:8899` 提供实时页面。

## 机器人侧操作（以 A 机为例，B 机相同）

```bash
./deploy_robot.sh A                                           # 同步 robot/ 到 ~/dora-stream
python3 ../../core/remote.py A '~/dora-stream/start.sh' </dev/null  # 后台启动，日志 ~/dora-stream/stream.log
python3 ../../core/remote.py A '~/dora-stream/stop.sh'  </dev/null  # 仅按 stream.pid 停止
```

常用环境变量（在 `start.sh` 中按需设置）：`STREAM_FPS`（默认 5）、`STREAM_JPEG_Q`（70）、`STREAM_WIDTH`（640，仅作用于视频流，`/snap.npz` 保持全分辨率）、`NO_HEAD=1`、`NO_WRIST=1`。

机载控制代码获取一帧腕部 RGB-D 示例：

```python
import urllib.request, io, json, numpy as np
z = np.load(io.BytesIO(urllib.request.urlopen('http://127.0.0.1:8890/snap.npz').read()))
bgr, depth_mm, K = z['color_bgr'], z['depth_mm'], json.loads(str(z['intrinsics']))
```

## 控制主机侧操作

```bash
./start.sh          # 同时连接 A、B（只连 A 用 ./start.sh A）；日志见 logs/dash.log
./stop.sh           # 停止页面服务与对应 SSH 隧道
```

前台运行可用 `python3 server.py --bots A,B`。只有在页面打开时才会从机器人拉流（关闭约 10 s 后自动停止），常驻服务对机器人零开销。

## 可选公网中转（frp + Vercel）

如需脱离本地控制主机直接通过浏览器查看，可按 `浏览器 → Vercel 无服务函数（vercel/api/f.js）→ frp 中转 → 机器人用户态 frpc → 127.0.0.1:8891（带密钥端口）` 部署：

- 机器人侧由 `start.sh`/`stop.sh` 启停独立用户态 frpc，不触碰系统 SSH 隧道；带密钥的 `8891` 端口只开放单帧 JPG 和 `state.json`，不开放 MJPEG 与 `/snap.npz`。
- 凭据统一放在本地被忽略的 `dash/.secrets`（`STREAM_KEY`、`PAGE_KEY`）、机器人端 `~/dora-stream/key` 与 `frpc-stream.toml`，以及 Vercel 加密环境变量中，不提交进仓库。
- 重新部署机器人端：`dash/deploy_public.sh`；重新部署页面：在 `dash/vercel` 下执行 `vercel deploy --prod`。
- 注意：机器人重启后推流和 frpc 不会自启，需手动执行一次 `~/dora-stream/start.sh`。
