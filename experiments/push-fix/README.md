# 推动作修复（未完成）

目标：打开相机壳和杯子的碰撞体（`DORA_TWIN_COLL=cam,cup`）后，`push` 技能仍能用，从而把这套更准确的碰撞模型设为默认。

现状：两轮开发 0/36。低接触点（x ≈ 0.21–0.29 m）处机械臂没有 IK 解。下一步考虑底盘前移，或改接触高度和俯角。

- `twin-push.patch`：改动 `core/harness/` 下的 executor、router、skills、watcher（低位推、相机壳后置、verify 检查推进量、物体找不到时 watcher 放行 release）。在仓库根目录执行 `git apply experiments/push-fix/twin-push.patch`。
- `pushx/ev.sh`、`pushx/ikprobe.py`：开发时用的评测脚本和 IK 可达性探测。
