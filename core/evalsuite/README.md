# 评测套件（`core/evalsuite/`）

在 `core/` 目录下使用 `ops/setup.sh` 创建的虚拟环境运行（`SUITE_PY` 可指定子进程解释器；AISLE 默认查找 `third_party/aisle/src`，也可用 `AISLE_SRC` 覆盖）：

```bash
python suite.py run --split heldout --n 20 --agent-n 8      # 运行完整基线表
python suite.py table evalsuite/out/<run>                    # 打印汇总表
python suite.py compare evalsuite/out/<runA> evalsuite/out/<runB>
python suite.py compare --revs <commitA> <commitB> --tasks find_avoid,handle_grasp --paths retry
python suite.py teach <task>                                 # 在训练种子上跑一次 LLM 重建 plans/<task>.json
python suite.py retrain --tasks pick_place,valve_turn --jobs 4
python suite.py tasks                                        # 查看任务定义、限制与失败类型
```

## 任务定义（`evalsuite/tasks.py`）

| 任务 | 场景 | 每种子随机项 | 成功条件（孪生真值） | 限制 |
|---|---|---|---|---|
| `valve_turn` | `suite_valve` | 杠杆根部 `x/y ±1.5 cm`、`z ±1 cm`；`j2–j4` 零位误差 `N(0, 0.04 rad)` | 杠杆转角 `>= 70°` | 600 s 仿真、600 条指令、3 次尝试 |
| `handle_grasp` | A 机孪生 | 阀门 `x 0.39 ±2.5 cm`、`y ±2 cm`、`yaw ±0.2 rad`；关节误差 `N(0, 0.03)`；相机外参误差 `2° / 1 cm` | 闭合帧两指同时接触手柄（`judge.py` 规则） | 1 次接触尝试、420 s 墙钟 |
| `pick_place` | `suite_pickplace` | 120 g 紫色 `8×2×8 cm` 薄板（`±1.5 cm`、`±0.6 rad`），绿色 13 cm 方框距 17 cm（`±2 cm`） | 静置 1.5 s 后板中心在方框内且不在爪中 | 600 s 仿真、600 条指令、3 次尝试 |
| `find_avoid` | `suite_findavoid` | 鸭子在前方 57–70 cm，3 个障碍物（仅保留存在 6 cm 余量路径的布局） | 鸭子落入臂系 `x 0.15–0.27 m`、`|y| ≤ 0.06 m`，无碰撞，障碍位移 `< 1.5 cm` | 400 s 仿真、150 条指令、3 次尝试 |

- 种子划分：训练集 `0–199`，留出集 `1000–1199`。开发只用训练种子，汇报用留出种子；全部运行默认开启 `--error random`。
- 如需把任务迁到其他场景（如房间场景），修改 `tasks.CONFIG` 中对应行即可（场景名见 `twin.SCENES`，成功判据按物体名读取）。
- `pick_place` 物体说明：单侧夹爪只能稳抓较薄物体（3 cm 立方体和鸭子易掉落），因此选用 2 cm 厚薄板；标定夹爪后指尖离地需 `>= 6 cm`，5 cm 高板不可达，现定为 8 cm（`SUITE_SLAB_H`）。

## 运行路径（`evalsuite/paths.py`）

| 路径 | 机制说明 |
|---|---|
| `memory` | 复用已存计划和历史最优变体，重绑定目标后直接执行 1 次；无世界模型、不调 LLM |
| `wm` | 用已存计划但不复用旧变体；经 IK 筛选和物理想象选出变体后执行 1 次；不调 LLM |
| `retry` | 用已存计划、无世界模型；失败后重巡视、重绑定目标并换下一个变体，最多 3 次；不调 LLM |
| `llm` | 无预设记忆；由 LLM 看腕部视图规划，开世界模型校验，最多 3 次尝试与 3 次 LLM 调用 |
| `full` | 组合路径：`memory` + 世界模型 + `retry`，不调 LLM |

在 `find_avoid` 导航任务（`evalsuite/nav.py`）上采用相同开关：`memory`/`wm`/`retry` 按已存描述符定位目标，`llm` 由大模型识别鸭子分段；`wm` 在点云构建的静态障碍信念场景中试跑候选路线并取首条无碰撞路线；`retry` 在行驶后够不到时重巡视并缩小安全余量重规划。`handle_grasp` 仅支持原生机载栈路径。

计划库 `plans/<task>.json` 由 `suite.py teach` 在训练种子上生成一次，评测期间只读不写。

## 失败类型与统计口径

- 通用失败：`crash`、`timeout` / `step_limit`、`llm_error`、`no_plan`、`skill:<原因>`（如 `unreachable`、`empty_grasp`、`dropped`、`blocked`、`target_lost`）、`false_claim`（机器人自报成功但真值未达标）。
- 任务细分失败：`valve_turn`（`no_turn`、`partial_turn`）；`pick_place`（`no_pick`、`dropped`、`missed_zone`、`still_held`、`knocked`）；`find_avoid`（`collision`、`out_of_reach`、`not_found`、`wrong_target`、`no_route`）；`handle_grasp`（`not_found`、`unreachable`、`miss`、`abort:<原因>`）。
- 统计检验：成功率报告 Wilson 95% 区间；`compare` 给出 B−A 差值及 Newcombe 95% 区间，同种子配对用精确 McNemar 检验，非配对用 Fisher 精确检验（`p < 0.05` 标星）。20 局样本仅能分辨约 30 个百分点以上的大差异，且未做多重比较校正。
- 进程预算：单次运行默认不超过 6 个并行进程（含世界模型的回合占 2 个进程，原生机载栈占 2 个，其余占 1 个；并发 LLM 回合上限 2 个）。

## Suite v2：`valve_turn` 六轴难度（`evalsuite/hard.py`）

```bash
python suite.py run --tasks valve_turn --paths memory,wm,retry --split heldout --n 40 --hard 0.6
python suite.py run ... --hard 1 --axes friction
python suite.py run ... --hard 1 --axes friction --hard-set friction=0.5
python evalsuite/hard_report.py evalsuite/out/<run>
```

不传 `--hard` 或设为 `0` 即退回 `suite v1`，完全不进入新代码路径（400 个种子的 XML、初始状态与首帧腕部画面逐字节一致）。开启后每个难度轴按 `(seed, axis)` 独立采样 `u ~ U(0, 1)`，取 `nominal + LEVEL × u × (extreme - nominal)`：

| 难度轴 | 标称值（`v1`） → 极值 | 物理依据 |
|---|---|---|
| `friction` | 阀门摩擦 `0.08` → `1.0 N·m` | 真实四分之一转球阀约 `1 N·m`，亦接近孪生臂完美抓取上限 |
| `lever` | `6.4 cm × 8 mm` → 长 `4.0–10.0 cm`、厚 `5–14 mm` | 覆盖 1/4" 到 1/2" 手柄与包胶厚度 |
| `reach` | 根部偏移 `dx +0..5 cm`、`dy ±5 cm`、`dz ±2.5 cm` | 贴近 0° 与 70° 旋转姿态的 IK 可达边界 |
| `clutter` | 无 → 侧方 6–10 cm 红邻杆 + 4–6 cm 灰块 | 模拟汇流排阀门与支架遮挡 |
| `joint` | `j2–j4` 零位误差 `N(0, 0.04)` → `N(0, 0.08) rad` | `0.08 rad` 约合 `52 ticks` 的 EEPROM 标定漂移 |
| `camera` | 无 → 深度 `σ = 0.02·z²`、`8%` 丢点、RGB 增益 `1±0.25`、像素噪声 `6` | 对齐 Gemini 335 级立体深度噪声特性 |

标准标定档位为 `LEVEL = 0.6`（训练种子 `0–19` 上 `retry` 约 `13/20`，`1.0` 档仅 `4/20`）。
