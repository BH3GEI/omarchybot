# OMARCHYBOT

OMARCHYBOT 是一套面向 SO-101 机械臂加三轮全向底盘的移动操作控制代码和 MuJoCo 数字孪生评测项目。整套代码可以在纯 CPU 环境下完成仿真、规划和控制，从底层 50 Hz 运动保护、手眼闭环技能，到中层物理仿真筛选、上层低频大模型规划都在这个仓库里。

两台原型实体机（Orange Pi AI Pro 20T + SO-101 + 腕部 RGB-D）完成早期数据采集后已经拆解。当前迭代统一在按实机数据标定的 MuJoCo 数字孪生上进行，仓库同时保留完整的实机驱动栈与标定脚本，真机与仿真共用同一套控制状态机、运动学安全检查和 HTTP 接口。

## 目录里有什么

仓库只有一个主分支 `main`，分为七个顶层目录。所有运行时和评测命令统一在 `core/` 目录下执行。

| 目录 | 内容说明 |
|---|---|
| `core/` | 孪生运行时与决策框架：`harness/`、`evalsuite/`、`skills/`、`plans/`、`tools_critic/`、`tests/`、`tools/`，以及 `suite.py`、`kin.py`、`core.py`、`demo.py`、`valve_bot.py` |
| `sim/` | 按实机数据标定的 MuJoCo 数字孪生（`twin.py`、`server.py`、`newbot_twin.py`）、场景资产，以及夹爪/打滑/下垂标定与蒸馏数据脚本 |
| `hardware/` | 实体机驱动栈（`runtime.py`、`gateway.py`、`hardware.py`、`flow.yml`、`bot.py`、`calib.py`）、`hub/`、`dash/` 与激光建图配置 `mapping/` |
| `viz/` | 仿真可视化回放与评测结果页面（`viz/site/`），以及离屏渲染、时间线组装和本地服务脚本（`viz/tools/`） |
| `experiments/` | 专题对照与排查脚本：`phase3/`、`wm_demo/`、`mj4b/`、`diag/`、`push-fix/`（进行中）、`wall-api/`、`inkling-multi/`、`atlas-scenes/` |
| `ops/` | `setup.sh`（建 `.venv` 并拉取 AISLE 到 `third_party/aisle`）、`fetch_assets.sh`（拉取 Release 资产并解压）、`smoke.sh`（环境自检） |
| `docs/` | 架构说明、实验记录与硬件笔记 |

## 核心实验结果

标准评测是 `suite v2` 的阀门旋转任务（`valve_turn`，难度 `--hard 0.6`），在留出种子 `1000–1079`（80 局）上按种子配对运行。这一档同时随机化六个条件：阀门摩擦（最高 1.0 N·m）、手柄长度和厚度、可达边缘偏移、邻近干扰物、关节零位误差（最高 0.08 rad）和腕部相机深度噪声。成功由仿真真值判定（转角 `>= 70°`），机器人自己只看腕部画面做判断。

| 路径 | 局数 | 成功（成功率） | 95% 置信区间 | 误报 | LLM 调用/局 | Token/局（入/出） | 决策耗时中位 | 单局墙钟中位 | 说明 |
|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `memory`（默认） | 80 | **70 (87.5%)** | [78, 93]% | 0 | 0 | 0 | — | 49 s | 复用计划库 + 蒸馏转角估计 + `fwd,enough` 再抓 |
| `retry`（默认） | 80 | **67 (83.8%)** | [74, 90]% | 0 | 0 | 0 | — | 53 s | 不跑物理想象，用打分器排候选，失败重看换方案（最多 3 次） |
| `wm` | 80 | **54 (67.5%)** | [57, 77]% | 0 | 0 | 0 | — | 273 s | IK 筛选加粒子信念 MuJoCo 仿真，开 `DORA_WM_EARLY` 提前结束 |
| `llm`（Kimi，带图） | 80 | **68 (85.0%)** | [76, 91]% | 0 | 1.1 | 4.5k / 1.7k | 15.2 s | 341 s | 无计划库时的冷启动入口，结合世界模型筛选 |
| `llm`（Inkling 云端，纯文本） | 80 | **56 (70.0%)** | [59, 79]% | 0 | 0.82 | 共 2.7k | 14.8 s | 180 s | 含 16 局上游 502 断连；剔除基础设施故障后为 `56/64 (87.5%)` |
| `react_move`（纯 VLM 对照） | 20 | **0 (0.0%)** | [0, 16]% | 14 | 62.1 | 957k / 19k | 7.0 s | 753 s | 只看 RGB 图直接输出末端位移与完成判断（与分层路径配对 `p < 1e-3`） |

在独立确认集 `1080–1159`（80 局）上，`memory` 从默认改进前的 `42/80` 提高到 `62/80`（McNemar 精确检验 `p = 2e-6`），`retry` 为 `70/80`，误报均为 `0`。更多消融对照和失败试验见 [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)。

## 怎么安装和运行

### 1. 安装环境与依赖

需要 Python 3.11、`uv` 和 CPU 版 MuJoCo（默认 `4.0.1`，传 `3.17.0` 可复现早期数据）。运动学库依赖 [BH3GEI/AISLE](https://github.com/BH3GEI/AISLE) 的 `hw-dora-bot` 分支（提交 `309216d`），`ops/setup.sh` 会自动建 `.venv` 并把 AISLE 检出到 `third_party/aisle`：

```bash
git clone https://github.com/BH3GEI/omarchybot.git
cd omarchybot
ops/setup.sh
```

### 2. 下载 Release 大文件

仿真回放录像、实机数据、标定证据、原始 SimReady 资产、评测结果和计划记忆库放在 GitHub Release（`v0.1.0-artifacts`），没有放进 Git。每个包内的路径都相对仓库根目录：

| 压缩包 | 大小 | 解压位置与内容 |
|---|---:|---|
| `omarchybot-viz-episodes.tar.gz` | 396 MB | `viz/site/ep/`、`viz/site/play/`：22 段孪生回合（主视角与碰撞体视角视频、时间线、腕部画面）和 10 段轨迹回放 |
| `omarchybot-real-data.tar.gz` | 441 MB | `core/data/real/`：两台实体机的回合 npz、腕部 RGB-D、手眼与水平标定、360° 激光雷达扫描 |
| `omarchybot-evidence.tar.gz` | 32 MB | `core/evidence/`：标定序列、腕部视角、技能调试帧、深度数据与日志 |
| `omarchybot-simready-raw.tar.gz` | 101 MB | `sim/simready_raw/`：8 个 SimReady 原始 USD 物体（CC BY 4.0） |
| `omarchybot-results.tar.gz` | 19 MB | `results/`：各轮实验的评测行（rows.jsonl）、报告与图 |
| `omarchybot-memory.tar.gz` | 小于 0.1 MB | `core/harness/out/`、`experiments/phase3/out/`：未进 Git 的计划记忆库 |

蒸馏小模型（`core/harness/final4_student.npz`、`core/harness/turnest_net.npz`）、打分器模型（`core/tools_critic/models/`）和任务计划库（`core/plans/`）已经在 Git 里，不需要另外下载。

在仓库根目录运行 `ops/fetch_assets.sh`（自动用 `gh release download`，没装 `gh` 时走 `curl`）下载并解压到仓库根：

```bash
ops/fetch_assets.sh
# 只拉回放录像包：
ops/fetch_assets.sh v0.1.0-artifacts 'omarchybot-viz-episodes*'
```

### 3. 冒烟检查与单元测试

```bash
ops/smoke.sh
```

`smoke.sh` 会检查模块导入、逐个运行 `core/tests` 里的单元测试，并在留出种子 `1000` 上用 `memory` 和 `retry` 各跑一局 `valve_turn`；出现崩溃时以非零状态退出。

### 4. 跑标准评测

评测命令在 `core/` 目录下执行：

```bash
source .venv/bin/activate
export AISLE_SRC="$PWD/third_party/aisle/src"
cd core

python suite.py run --tasks valve_turn --paths memory,retry --split heldout --n 20 --hard 0.6 --jobs 4
python suite.py table evalsuite/out/<run_dir>
python suite.py compare evalsuite/out/<run_A> evalsuite/out/<run_B>
```

如果要跑 `llm` 路径，通过环境变量配置兼容 Anthropic Messages 接口的地址、模型和密钥：

```bash
export DORA_LLM_BASE="https://your-llm-endpoint"
export DORA_LLM_MODEL="your-model-name"
export DORA_LLM_KEY="your-api-key"
```

### 5. 起数字孪生网关与本地回放页

起 MuJoCo 孪生服务（接口和实机 `:8877` 一致）：

```bash
source .venv/bin/activate
export AISLE_SRC="$PWD/third_party/aisle/src"
python sim/server.py --scene valve --error fitted

# 另一终端发送指令或查真值
DORA_SIM=http://127.0.0.1:8877 hardware/b goto B 0.24 0.03 0.20 p=.35
curl http://127.0.0.1:8877/sim/truth
```

解压录像包后，起本地回放页（支持 HTTP Range 拖动进度条）：

```bash
python viz/tools/serve.py viz/site 8790
```

## 还没做完的事（初步设想）

- **修推动作与默认打开碰撞体（`experiments/push-fix`，进行中）**：补上相机壳（`cam`）和杯子（`cup`）碰撞后，现有 `push` 技能会撞相机壳并把杯子推倒，低接触点在 `x ≈ 0.21–0.29 m` 处 IK 无解。计划加底盘前移或换低俯角避开相机壳、按倾倒高度限制推杯高度，修好后把 `cam,cup` 设为默认开启，并对齐 `pick_place` 的世界模型判据和评测判据。
- **孪生内自动迭代回路**：把训练种子的执行记录持续回流给打分器和计划库，自动重训后在留出集上做配对 `compare`，变好才合入、变差就回滚；同步补充接触后阻滞信息的在线参数更新。
- **实体机升级与遥操作**：后续若复装实体机，优先评估换用 SO-ARM102（碳纤维臂、STS3250 舵机、85 mm 平行夹爪）；同时计划在 `viz/` 轨迹回放界面加上浏览器拖拽遥操作，用来做人工对照基线和采单次示教。
- **多机同场景协作**：当前 `experiments/inkling-multi/` 里每台机器人各占一个独立的 MuJoCo 世界，后续计划把多套机械臂放进同一个 `sim/twin.py` 场景，加入双机防碰撞和统一 HTTP 调度。

## 文档索引

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)：三层架构、50 Hz 运动保护和真机/仿真边界
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)：实验记录、消融结果和失败对照
- [docs/HARDWARE_NOTES.md](docs/HARDWARE_NOTES.md)：SO-101 实机标定、肘部下垂模型、Orange Pi + dora 经验、安全规矩与 SO-ARM102 / AIEP 说明
- [LICENSE](LICENSE)：Apache-2.0 许可证
- [NOTICE](NOTICE)：第三方资产来源与许可证
