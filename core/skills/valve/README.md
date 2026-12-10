# `valve` — 旋转橙色四分之一转阀门（B 机，草稿模板）

这是用来验证「示教 → 回放 → 实时偏置」流程的代表任务。当前为待补录模板：尚未拿到 B 机上首次完整的实机示教轨迹。

## 示教文件需要包含什么

- `demo.jsonl`：B 机原始舵机刻度轨迹（预抓 → 闭合夹紧 → 抬转杠杆 90° → 松爪 → 退回），夹爪开合记录在 `grip` 通道。
- `header.meta`（实时偏置必填字段）：
  - `object.ctr`：录制时杠杆枢轴/中心在 B 机臂基坐标系下的三维位置（来自腕部深度 `valve_bot.lever`）
  - `object.angle`：旋转前杠杆初始角度（rad）
  - `base.approach`：底盘接近阶段的目标位置（如 `valve_approach.py` 的 `[X, Y]`）

## 三种录制方式

1. **从控制器日志转换**（B 机流默认 5 Hz 写入 `events.jsonl`）：
   ```bash
   hardware/b fromlog B valve <t_start_unix> <t_end_unix> meta='{"task":"valve","object":{"ctr":[x,y,z],"angle":a},"base":{"approach":[X,Y]}}'
   ```
2. **控制器实时录制（30 Hz）**：
   ```bash
   hardware/b rec B valve start
   # 执行一次完整抓转
   hardware/b rec B valve stop
   hardware/b pull B valve
   ```
   拉回后往文件头补全 `meta`。
3. **拖拽示教**：`hardware/b teach B valve s=20`（操作员用手托住并引导机械臂）。

## 带实时偏置的回放流程

`program.py` 在 B 机本机按以下顺序执行：用腕部深度相机测出当前杠杆中心 → 计算 `bias = ctr_now - meta.object.ctr`（上限 5 cm，超出则先由 `valve_approach.py` 移动底盘）→ 下发 `bias` → 下发 `traj demo=valve` → 再次观测确认杠杆已转到位。阀门在两次运行间挪动几厘米时，由实时偏置直接吸收。
