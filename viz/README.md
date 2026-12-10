# 仿真轨迹回放与评测结果界面（`viz/`）

静态网页目录 `viz/site/`（`index.html` + `app.js` + `style.css` + JSON + MP4）提供两个视图：

- **单局轨迹回放**：同步播放第三人称与腕部相机双视角视频（时间轴为仿真时间），联动展示决策时间线、真值与机器人自估转角曲线、带噪声的腕部观测图及 Set-of-Mark 分割框；支持暂停、拖动、0.5–16 倍速和锚点直链 `#replay/<id>@<秒>`。
- **评测结果对比**：汇总各实验目录的 `rows.jsonl`（自动合并重复副本），展示各实验与路径的成功率、Wilson 95% 置信区间、误报数、平均真值角、指令/仿真/墙钟开销与失败原因，并支持任意两组实验按种子配对统计（McNemar 精确检验与 Newcombe 区间），点击种子格子可直接打开对应回放。

## 生成与本地预览流程

1. **录制轨迹**：设置环境变量 `DORA_TRACE=<目录>` 开启只读轨迹录制（`core/evalsuite/trace.py`，默认关闭）。批量重录可用 `viz/tools/rerun.sh OUT 1 retry:1001 wm:1004`（传 `0` 为不录制对照，亦支持 `task/path:seed` 写法）。
2. **离屏渲染视频**：
   ```bash
   python viz/tools/render.py TRACE_DIR OUT.mp4
   ```
   以 10 fps 离屏渲染双视角视频（需安装 `imageio-ffmpeg` 提供 `ffmpeg`）。
3. **组装页面数据**：
   ```bash
   python viz/tools/build_episode.py TRACE_DIR OUT.mp4 <id> "标题" "说明"
   python viz/tools/build_board.py
   ```
   分别写入 `viz/site/ep/<id>/`、`episodes.json` 和 `board.json`。
4. **启动本地静态服务**：
   ```bash
   python viz/tools/serve.py viz/site 8790
   ```
   `serve.py` 支持 HTTP Range 请求（Safari/移动端拖动 MP4 进度条必需）。如需无头浏览器截图验证，使用实时 CDP 脚本 `viz/tools/shot_cdp.py`（Chrome 默认 `--screenshot` 使用虚拟时钟会导致 `<video>` 黑屏）。

## 在线发起单局仿真（`viz/tools/play.py`）

如需在网页中按种子实时触发一局孪生仿真，可运行：

```bash
python viz/tools/play.py viz/site 8790 .
```

- 提供静态页及 `/api/play` 接口（发起任务、查询队列、按偏移增量拉取决策流与实时画面、取消当前任务）；同一时刻运行 1 局，最多排队 4 局。
- 后台调用 `python -m evalsuite.worker <job>`，配合 `DORA_TRACE`、`DORA_TRACE_LIVE=10` 及独立进程 `liverender.py` 定时输出实时帧；跑完后自动渲染 MP4 并生成回放条目到 `viz/site/play/`。
- `viz/tools/taskmeta.py` 为各任务（`valve_turn`、`door_push`、`cup_push`、`drawer_pull`、`button_press`、`stack_blocks`）定义对应的进度曲线与成功阈值线。注意 `valve_v2_mlp5.json` 打分器仅在阀门任务上训练，发起其他生成任务时打分器保持关闭。
