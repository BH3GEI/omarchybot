# 本地模型决策层与多机器人分配

框架的 LLM 路径改用本地模型服务（兼容 Anthropic Messages 接口），与云端模型对比；另附多机器人任务分配演示。

- `twin-ink2.patch`：改动 `core/evalsuite/worker.py`、`core/harness/llm.py`、`core/suite.py`（超时、curl 传输选项、多机入口）。在仓库根目录执行 `git apply experiments/inkling-multi/twin-ink2.patch`。
- `multi.py`：多机看板，模型根据路程和作业时间给各机器人分配子任务。
- `stress.py`：并发压测（`DORA_LLM_BASE`、`DORA_LLM_KEY`）。
- `report.py`、`table.md`：结果表（valve_turn，`--hard 0.6`，留出种子 1000–1079）。

结果（n = 80）：本地模型 56/80（其中 16 局因上游 5xx 失败，按失败计），云端模型 68/80，memory 70/80，retry 67/80，wm 54/80；所有路径误报为 0。
