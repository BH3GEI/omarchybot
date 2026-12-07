# WALL-X API 测试

用孪生画面对云端 VLA 模型（WALL-X API，`franka` 本体）做零样本单帧测试。结果：预测动作没有朝向目标（每步只靠近约 5%），没有继续。

- `tools_wall/wall_ping.py`：发一帧孪生画面，打印延迟和返回动作。
- `tools_wall/wall_targets.py`：按目标逐个请求、只换文字指令请求，比较预测动作与目标方向。

密钥从环境变量 `WALLX_API_KEY` 读取，不落盘。
