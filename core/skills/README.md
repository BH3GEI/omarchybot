# 示教技能目录（`core/skills/`）

本目录按任务建子文件夹，采用「单次示教 → 安全回放 → 感知实时偏置」思路（WetRobo 方法），把每个任务的示教轨迹和执行脚本放在一起；需要看某个技能从裸回放到完整程序的演变，直接查看 `git log -p core/skills/` 即可。

```text
core/skills/<task>/
  demo.jsonl      示教轨迹（dora-demo/1 格式，见下），原始舵机刻度按机器区分
  README.md       任务说明、录制方式与实测回放误差
  program.py      （可选）机载完整程序：感知 → 算偏置 → 回放 → 自检
  make_demo.py    （可选）生成示教轨迹的控制脚本
  run-*.jsonl     （可选）回放时记录的实际执行轨迹
```

## 轨迹格式 `dora-demo/1`（JSONL）

第 1 行为文件头：

| 字段 | 含义 |
|---|---|
| `format` | 固定为 `"dora-demo/1"` |
| `name`、`bot` | 示教名称与录制机器（`A` 或 `B`；原始刻度不跨机复用） |
| `source` | 来源：`teach`（拖拽示教）、`record`（控制器录下的运动）或 `events`（从 5 Hz 状态日志转换） |
| `rate` | 标称采样频率（Hz，`teach`/`record` 为 30，`events` 为 5） |
| `ranges` | 录制时的舵机 EEPROM 限位范围 |
| `meta` | 任务附加信息，如录制时物体在臂基坐标系下的位姿、底盘接近目标等 |

第 2 行起每行为一拍采样：

| 字段 | 含义 |
|---|---|
| `t` | 距首拍的时间（秒） |
| `raw` | 6 个舵机实测位置（ticks，ID `1–6`） |
| `tcp` | 夹爪 TCP 三维坐标（m，臂基坐标系，经 `kin` 与 `DELTA` 修正，`x` 前、`y` 左、`z` 上） |
| `pitch` | 工具俯仰角（rad，正值为朝下） |
| `grip` | 夹爪刻度（约 `2996` 张开、约 `2060` 闭合） |
| `base` | 底盘速度 `[vx, vy, wz]`（有速度指令时为指令值，否则为 0；`events` 中为实测值） |

读取接口：`demo.load(path) -> (header, samples)`。
