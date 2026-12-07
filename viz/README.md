# 轨迹回放界面（viz/）

静态页面 `viz/site/`（index.html + app.js + style.css + JSON + MP4），两页：
- **一局回放**：孪生回合的视频（上：第三人称，下：腕部相机），时间 = 仿真时间，与决策时间线、真值/自估转角曲线、机器人实际看到的腕部画面与 Set-of-Mark 同步。可暂停、拖动、0.5–16 倍速，点时间线跳转；链接 `#replay/<id>@<秒>`。
- **评测结果**：所有 worktree 的 suite 结果（rows.jsonl，同内容副本合并），实验 × 路径的成功率与 Wilson 区间、误报、平均真值角、尝试/指令/仿真/墙钟、LLM 次数、想象次数、失败原因；两个实验按种子配对（McNemar 精确 + Newcombe 区间），种子格子能点开已有回放。

## 流程（全部计算在 mini 上，本机只改代码）
1. 录制：`DORA_TRACE=<dir>` 打开 evalsuite/trace.py（默认关；只读状态）。`viz/tools/rerun.sh OUT 1 retry:1001 wm:1004` 用 suite 一样的 job（--hard 0.6、heldout）重跑并录制；`OUT 0 ...` 是不录制的对照。
2. 渲染：`$PY viz/tools/render.py TRACE_DIR OUT.mp4`（MuJoCo 离屏，10 fps，ffmpeg 来自 the compute host 的 ~/dora/vizvenv 里的 imageio-ffmpeg）。
3. 组装：`python3 viz/tools/build_episode.py TRACE_DIR OUT.mp4 <id> "标题" "说明"` → site/ep/<id>/ 和 episodes.json；`python3 viz/tools/build_board.py` → site/board.json（只读结果文件）。
4. 发布：`rsync -a --delete viz/site/ $HOST:dora/vizsite/`；服务 `~/dora/vizserve.py`（= tools/serve.py，支持 Range，iOS 播放/拖动需要），端口 8790，PID 在 the compute host 的 ~/dora/vizserve.pid。
5. 截图：`~/dora/vizvenv/bin/python viz/tools/shot_cdp.py http://127.0.0.1:8790 viz/out/shots`（实时 CDP；Chrome 的 --screenshot 用虚拟时间，视频是黑的）。

## 在线运行（第二轮）
- 服务 `viz/tools/play.py SITE PORT CODE`：静态站点 + `/api/play`（POST 开局、GET 队列、GET `/api/play/<id>?from=N` 增量决策流和最新画面、POST `.../cancel`）。同时只跑 1 局，最多排 4 局。
- 一局 = `python -m evalsuite.worker <job>`（和 suite 同样的 job），环境 `DORA_TRACE` + `DORA_TRACE_LIVE=10`，再加所选开关（`DORA_TURN=student`；`DORA_WM_CRITIC=tools_critic/models/valve_v2_mlp5.json`，`DORA_WM_CRITIC_K=3`）。`liverender.py` 是独立进程，读 live.npy 渲染 live.jpg。结束后 render.py → build_episode（dest=site/play）。
- CODE 必须是 **twin-viz-play** 分支（twin-viz + twin-turn2 + twin-critic2），否则开关不存在。部署：`zsh viz/tools/deploy_play.sh [../viz-play]`。
- 截图/JS 检查：`~/dora/vizvenv/bin/python viz/tools/shot_play.py http://127.0.0.1:8790 OUT '<job json>'`（会真的在线运行）；`dbg_cdp.py URL 'js 表达式' ...` 查页面状态。

## 第三轮
- 在线运行直接跑 twin-v2 代码（部署的是本 worktree：`zsh viz/tools/deploy_play.sh`，不再要 twin-viz-play）。开关默认随代码（DORA_TURN=student；critic 只排 retry）；页面选项：转角估计 默认/关，打分器 默认/全关/强开。
- 新任务（door_push、cup_push、drawer_pull、button_press、stack_blocks，SUITE_GEN=1）：在线运行只有 memory/retry；**critic 固定关**（模型只训过阀门，integ4 的默认会让 gen 任务的 retry 结果与 gen_c1 不同）。
- `viz/tools/taskmeta.py`：每个任务的进度量（阀门角/门角/抽屉 cm/按钮 mm/杯子推进/木块高度）和判据线，render.py 出 series.prog，页面按任务画图。
- 评测结果：默认对比 base vs integ4；gen_c1 作为 standard（≥3 个新任务、n≥20）。录制：`viz/tools/record_r3.sh`、`record_r3b.sh`（rerun.sh 支持 `task/path:seed`）。
