# 机载数据录制与回放层（`hardware/hub/data/`）

整套模块运行在机器人本机，由 `install.sh` 创建 `~/.venvs/hub-data` 虚拟环境，`./deploy.sh A|B` 部署到 `~/dora-control-hub-data`，录制数据统一写入 `~/dora-data/`。

## 文件说明

| 文件 | 作用 |
|---|---|
| `recorder.py` | 直接复用 `dora-hub` 的 `dora-parquet-recorder`，按字节原样录制所有接入话题；支持回合分段（每 10 分钟一段，关闭时 zstd 压缩）、空闲标记（等待大模型期间）与自动/手动标注，并向视频节点发送分段信号 |
| `video.py` | 实时把到达的相机帧（JPEG 或原始 bgr8/rgb8）编成 H.264 分片 MP4（每段一个文件）并输出 `frames.csv`（帧号与到达时间） |
| `ctl.py` | 本地 UDP 控制工具：开/关回合（`episode --task`、`end`）、打标注（`label failure\|correction\|success --note --ago --span`）、标记等待（`mark llm_wait start\|stop`） |
| `replay.py` | 将录下的回合按原输出 ID、原负载和原时序回放进 dataflow，支持 `SPEED` 调速和 `SKIP_IDLE=1` 跳过空闲段 |
| `check_replay.py` | 回放验证接收端，核对消息数、字节一致性、JPEG 解码与时序误差 |
| `export_lerobot.py` | 离线将回合导出为 LeRobot v3 数据集（直接调用 `lerobot 0.4.4` 的 `LeRobotDataset` 接口） |
| `synth.py`、`flow_test.yml` | 独立测试流：用 `seed/` 中的实机静态图合成 30 Hz 状态、指令和 30 Hz JPEG 画面 |
| `flow_replay.yml`、`attach.yml` | 回放演示流，以及无侵入追加到主控 `flow.yml` 的节点片段 |
| `measure.py`、`py` | 节点 CPU/内存/磁盘增速统计工具；`py` 包装脚本用来绕过 `dora` 解析软链导致跳出 venv 的问题 |

## 磁盘目录结构

```text
~/dora-data/<YYYYmmddTHHMMSS>_<robot>_eNNNN/
  episode.json        回合 ID、机器人、任务名、起止时间、状态、分段列表与计数
  events.jsonl        逐行落盘：回合/分段边界、空闲区间、llm_wait 起止、自动与手动标注
  seg_0000/
    state.parquet     原始状态报文（timestamp、原始字节与 JSON 元数据）
    command.parquet   原始控制报文
    image.mp4         H.264 fMP4（进程异常退出仍可解码）
    image.frames.csv  帧号、纳秒时间戳与 PTS（ms）
```

## 接入主控、回放与导出

将 `attach.yml` 追加到主控 `flow.yml` 的 `nodes:` 下即可，无需改动既有节点（已在 `dora 1.0.0-rc.4` 下通过 `dora validate`）。

机器人本机控制回合与打标：

```bash
~/.venvs/hub-data/bin/python ~/dora-control-hub-data/ctl.py episode --task "pick the duck"
~/.venvs/hub-data/bin/python ~/dora-control-hub-data/ctl.py mark llm_wait start
~/.venvs/hub-data/bin/python ~/dora-control-hub-data/ctl.py label failure --note "missed grasp" --ago 2 --span 5
```

回放与 LeRobot v3 导出：

```bash
dora run flow_replay.yml                        # 可设 EPISODE=latest|<目录>、SPEED、SKIP_IDLE
python export_lerobot.py ~/dora-data/<ep> [...] --root ~/lerobot-data/A-flywheel --repo-id dora/A-flywheel --cut-idle --verify
```

## A 机实测开销（2026-10-29，30 Hz 状态 + 30 Hz 640×480 JPEG，与建图栈同跑）

- **计算开销（10 分钟均值，按单核占比）**：`recorder.py` 占 CPU `3.5%`、峰值内存 `148 MB`；`video.py`（JPEG 解码 + x264 veryfast CRF 28）占 CPU `43.9%`、峰值内存 `212 MB`；共编码 `18139/18139` 帧，丢帧 `0`。
- **磁盘增速（分段 zstd 压缩后）**：视频约 `89 MB/h`（`~190 kb/s`）、状态约 `8 MB/h`（未压缩约 `265 MB/h`）、`frames.csv` 约 `3 MB/h`，合计约 `100 MB/h`（24 小时约 `2.4 GB`；高动态真实画面视频码率约升至 `0.2–0.7 GB/h`）。
- **回放精度（124 s 回合）**：`state 3747/3747`、`command 52/52`、`image 3744/3744` 零丢包，负载逐字节一致，相邻消息时序误差中位 `1.9 ms`（p95 `4.3 ms`）；开启 `SKIP_IDLE=1` 跳过 `66.3 s` 空闲后回放仅耗时 `57 s`。
- **LeRobot 导出**：2 段合成回合切掉空闲段后生成 15 段 LeRobot v3 回合（2791 帧，耗时 `138 s`），样本格式为 `image (3, 480, 640)`、`state (18,)`、`action (18,)`。
