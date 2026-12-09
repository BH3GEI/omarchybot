<div align="center">

# OMARCHYBOT

**面向低成本移动操作平台的纯 CPU 数字孪生与三层控制框架**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-4.0.1-informational.svg)](#复现指南)
[![Python](https://img.shields.io/badge/Python-3.11-informational.svg)](#复现指南)
[![Release](https://img.shields.io/badge/Release-v0.1.0--artifacts-success.svg)](https://github.com/BH3GEI/omarchybot/releases/tag/v0.1.0-artifacts)

[摘要](#摘要) · [演示视频](#演示视频) · [实验结果](#实验结果) · [复现指南](#复现指南) · [目录结构](#目录结构) · [详细文档](#详细文档) · [引用](#引用)

</div>

---

## 摘要

在无 GPU 算力、存在厘米级运动学标定误差且接触过程丰富的低成本移动操作平台（SO-101 机械臂 + 三轮全向底盘 + 腕部 RGB-D 相机）上，直接让视觉大语言模型逐帧输出末端控制动作既耗时又容易误报。本项目构建了一套按实机采集数据标定（夹爪几何、肘部下垂刚度 `K = 4.06 N·m/rad`、底盘打滑与激光房间地图）的纯 CPU MuJoCo 数字孪生与三层控制框架：上层以低频（约 0.1 Hz）大语言模型负责未知任务规划，中层以约 1 Hz 结合运动学筛选、轻量打分器与粒子信念物理仿真评估候选方案，底层以 50 Hz 手眼闭环技能、蒸馏小模型（末端接触 `final4` 与转角估计 `turnest`）及运动学安全检查完成执行。真实机载驱动栈与数字孪生共用同一套控制状态机与 HTTP 接口。在六轴随机化标准基准 `valve_turn`（`--hard 0.6`，留出种子 `1000–1079`，`n = 80`）上，分层路径达到 `70/80`（`memory`，`87.5%`）、`68/80`（`llm`，`85.0%`）与 `67/80`（`retry`，`83.8%`），误报均为 `0`；相比之下，纯视觉大模型直接控制基线 `react_move` 仅为 `0/20`（误报 `14`，配对 `p < 1e-3`），每局输入 token 消耗相差两个数量级以上。

---

## 演示视频

以下展示三类代表性操作任务的仿真回放（上方为第三人称视角，下方为机器人实际看到的腕部视角；点击画面或下方链接可直接查看 Release `v0.1.0-artifacts` 中的完整高清 `.mp4` 录像）：

<table>
  <tr>
    <td align="center" width="33%">
      <a href="https://github.com/BH3GEI/omarchybot/releases/download/v0.1.0-artifacts/demo-valve-turn.mp4">
        <img src="docs/assets/demo-valve-turn.gif" width="100%" alt="阀门旋转任务演示" />
      </a>
      <br />
      <b>阀门旋转（<code>valve_turn</code>，种子 1014）</b>
      <br />
      <code>--hard 0.6</code>，<code>retry</code> + <code>turnest</code> 估计器<br />
      单次尝试转至 <b>84.9°</b>，误报 0<br />
      <a href="https://github.com/BH3GEI/omarchybot/releases/download/v0.1.0-artifacts/demo-valve-turn.mp4">完整视频 (.mp4, 9.6 MB)</a>
    </td>
    <td align="center" width="33%">
      <a href="https://github.com/BH3GEI/omarchybot/releases/download/v0.1.0-artifacts/demo-drawer-pull.mp4">
        <img src="docs/assets/demo-drawer-pull.gif" width="100%" alt="拉抽屉任务演示" />
      </a>
      <br />
      <b>拉抽屉（<code>drawer_pull</code>，种子 1002）</b>
      <br />
      多任务泛化，<code>retry</code> 路径<br />
      腕部视觉对齐把手并平滑拉出<br />
      <a href="https://github.com/BH3GEI/omarchybot/releases/download/v0.1.0-artifacts/demo-drawer-pull.mp4">完整视频 (.mp4, 7.8 MB)</a>
    </td>
    <td align="center" width="33%">
      <a href="https://github.com/BH3GEI/omarchybot/releases/download/v0.1.0-artifacts/demo-stack-blocks.mp4">
        <img src="docs/assets/demo-stack-blocks.gif" width="100%" alt="木块叠放任务演示" />
      </a>
      <br />
      <b>木块叠放（<code>stack_blocks</code>，种子 1006）</b>
      <br />
      多任务泛化，<code>retry</code> 路径<br />
      抓取、搬运并叠放至目标区（水平偏差 2.6 cm）<br />
      <a href="https://github.com/BH3GEI/omarchybot/releases/download/v0.1.0-artifacts/demo-stack-blocks.mp4">完整视频 (.mp4, 3.0 MB)</a>
    </td>
  </tr>
</table>

> 更多 22 段含碰撞体对比视角的仿真回放、10 段精选轨迹可视化录像以及多机协调闭环日志（离线排程 `28/30` 完成、2 机并行与排队闭环，源码见 `experiments/inkling-multi/`）统一托管在 Release `v0.1.0-artifacts`。

---

## 实验结果

<div align="center">
  <img src="docs/assets/benchmark-compare.png" width="96%" alt="valve_turn 标准评测成功率与每局 LLM 输入 token 对比" />
  <br />
  <sub>图 1：标准评测 <code>valve_turn</code>（<code>--hard 0.6</code>，留出种子 <code>1000–1079</code>）各路径成功率（含 95% Wilson 置信区间）与单局 LLM 输入 token 分布（对数坐标）。</sub>
</div>

<br />

### 标准基准主表（`valve_turn`，`--hard 0.6`，留出种子 `1000–1079`）

评测同时随机化六个物理与感知轴：阀门摩擦（最高 `1.0 N·m`）、手柄尺寸、可达边缘偏移、邻近干扰物、关节零位误差（最高 `0.08 rad`）与腕部深度相机噪声。成功由仿真真值独立判定（转角 `>= 70°`），机器人仅依据自身腕部观测与本体读数完成控制和自检。

| 路径 | 局数 `n` | 成功（成功率） | Wilson 95% 区间 | 误报 | LLM 调用/局 | Token/局（入/出） | 决策耗时中位 | 单局墙钟中位 | 说明 |
|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `memory`（默认） | 80 | **70 (87.5%)** | [78, 93]% | 0 | 0 | 0 | — | 49 s | 复用计划库 + 蒸馏转角估计 + `fwd,enough` 在线补距再抓 |
| `retry`（默认） | 80 | **67 (83.8%)** | [74, 90]% | 0 | 0 | 0 | — | 53 s | 无物理想象，打分器排序，失败后重巡视切换候选（最多 3 次） |
| `wm` | 80 | **54 (67.5%)** | [57, 77]% | 0 | 0 | 0 | — | 273 s | IK 筛选 + 粒子信念 MuJoCo 仿真，含 `DORA_WM_EARLY` 提前停止 |
| `llm`（Kimi，多模态） | 80 | **68 (85.0%)** | [76, 91]% | 0 | 1.1 | 4.5k / 1.7k | 15.2 s | 341 s | 无计划库时的冷启动规划入口，结合世界模型校验 |
| `llm`（Inkling 云端，纯文本） | 80 | **56 (70.0%)\*** | [59, 79]% | 0 | 0.82 | 共 2.7k | 14.8 s | 180 s | 含 16 局上游 HTTP 502 断连；剔除基础设施故障后有效局 `56/64 (87.5%)` |
| `react_move`（纯 VLM 对照） | 20 | **0 (0.0%)** | [0, 16]% | 14 | 62.1 | 957k / 19k | 7.0 s | 753 s | 仅看 RGB 图像直接输出末端位移与完成判断（与分层路径配对 `p < 1e-3`） |

### 关键消融与复核结论

- **独立确认集复核（`1080–1159`，`n = 80`）**：加入 `DORA_GRIP=fwd,enough` 与 `REGRASP=12` 后，`memory` 成功率从 `42/80` 提升至 `62/80`（McNemar 精确检验 `p = 2e-6`），`retry` 为 `70/80`，误报均为 `0`。
- **转角估计器消除误报**：开启蒸馏转角估计器 `DORA_TURN=student`（离线留出 MAE `2.5°`）后，三条无 LLM 路径总误报从 `32` 降至 `1`，`retry` 成功数从 `51/80` 升至 `68/80`（`p < 0.001`）。
- **想象提前终止与引擎升级**：`DORA_WM_EARLY=1` 在 80 局行为逐行一致的前提下减少 `26%` 物理想象耗时；仿真引擎从 MuJoCo `3.17` 切换至 `4.0.1` 后阀门三路径成功率完全一致（`70/67/54`，`p = 1.0`）。
- **失败对照与边界记录**：云端零样本 VLA（WALL-API）、纯 VLM 控制（`react_move`）、Code-as-Policy（`DORA_CODEPOL`，四任务 `10/40`）及每步 `watcher` 的完整实测数据与排查结论详见 [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)。

---

## 复现指南

### 1. 环境安装与 AISLE 依赖

需要 Python 3.11、`uv` 与 CPU 版 MuJoCo（默认 `4.0.1`，传入 `3.17.0` 可复现早期记录）。运动学库依赖 [BH3GEI/AISLE](https://github.com/BH3GEI/AISLE) 的 `hw-dora-bot` 分支（锁定提交 `309216d`），`ops/setup.sh` 会自动建 `.venv` 并将 AISLE 检出至 `third_party/aisle`：

```bash
git clone https://github.com/BH3GEI/omarchybot.git
cd omarchybot
ops/setup.sh
```

### 2. 下载 Release 资产（`v0.1.0-artifacts`）

轻量模型权重（`core/harness/*.npz`、`core/tools_critic/models/`）已随 Git 提供，大体积录像、实机数据、标定证据与评测输出托管在 GitHub Release（`v0.1.0-artifacts`），压缩包内路径均相对仓库根目录对齐，两个大包按目录拆成若干个约 80 MB 的分包，每个分包可以单独解压：

| 资产文件 | 大小 | 内容与解压位置 |
|---|---:|---|
| `demo-valve-turn.mp4` / `demo-drawer-pull.mp4` / `demo-stack-blocks.mp4` | 3.0–9.6 MB | 本页顶部 3 段代表性任务高清演示录像（独立直链） |
| `omarchybot-viz-episodes-part01…06.tar.gz` | 共 378 MB | 22 段含碰撞视角的仿真回放与 10 段轨迹可视化录像（解压至 `viz/site/`） |
| `omarchybot-real-data-part01…08.tar.gz` | 共 421 MB | 两台实体机实采数据：回合 `.npz`、腕部 RGB-D、标定与 360° 雷达（`core/data/real/`） |
| `omarchybot-evidence.tar.gz` | 31.6 MB | 标定与技能调试帧、深度数组与日志（`core/evidence/`） |
| `omarchybot-simready-raw.tar.gz` | 101.5 MB | 8 个 SimReady 原始 USD 场景道具（CC-BY-4.0，`sim/simready_raw/`） |
| `omarchybot-results.tar.gz` | 19.2 MB | 18 组实验原始输出、评测行与多机协调日志（`results/`） |
| `omarchybot-memory.tar.gz` | 2 KB | 补充计划记忆库（`core/harness/out/`、`experiments/phase3/out/`） |

在仓库根目录运行 `ops/fetch_assets.sh`（优先调用 `gh release download`，未安装 `gh` 时自动经公开 API 使用 `curl`）即可拉取并原地解压：

```bash
# 拉取全部资产
ops/fetch_assets.sh

# 按需只拉取仿真回放录像包
ops/fetch_assets.sh v0.1.0-artifacts 'omarchybot-viz-episodes*'
```

### 3. 标准评测

所有评测命令统一在 `core/` 目录下执行：

```bash
source .venv/bin/activate
export AISLE_SRC="$PWD/third_party/aisle/src"
cd core

# 在留出集上运行 memory 与 retry（无需 LLM 密钥）
python suite.py run --tasks valve_turn --paths memory,retry --split heldout --n 20 --hard 0.6 --jobs 4
python suite.py table evalsuite/out/<run_dir>
python suite.py compare evalsuite/out/<run_A> evalsuite/out/<run_B>
```

运行 `llm` 路径时，配置兼容 Anthropic Messages 协议的环境变量即可：

```bash
export DORA_LLM_BASE="https://your-llm-endpoint"
export DORA_LLM_MODEL="your-model-name"
export DORA_LLM_KEY="your-api-key"
```

### 4. 启动数字孪生网关与本地轨迹回放界面

```bash
# 终端 1：启动 MuJoCo 孪生 HTTP 网关（与实机 :8877 接口一致）
source .venv/bin/activate
export AISLE_SRC="$PWD/third_party/aisle/src"
python sim/server.py --scene valve --error fitted

# 终端 2：发送控制指令或查询仿真真值
DORA_SIM=http://127.0.0.1:8877 hardware/b goto B 0.24 0.03 0.20 p=.35
curl http://127.0.0.1:8877/sim/truth

# 启动本地轨迹回放与评测结果页面（需先解压 omarchybot-viz-episodes.tar.gz）
python viz/tools/serve.py viz/site 8790
```

---

## 目录结构

仓库采用单一主分支 `main`，分为七个顶层目录：

| 目录 | 说明 |
|---|---|
| `core/` | 孪生运行时与三层控制框架（`harness/`、`evalsuite/`、`skills/`、`plans/`、`tools_critic/`、`tests/`、`tools/`、`suite.py`、`kin.py`、`core.py`、`demo.py`、`valve_bot.py`）；所有评测命令在此目录执行 |
| `sim/` | 按实机数据标定的 MuJoCo 数字孪生（`twin.py`、`server.py`、`newbot_twin.py`）、场景资产及夹爪/打滑/下垂标定与蒸馏数据脚本 |
| `hardware/` | Orange Pi + `dora` 实体机驱动栈（`runtime.py`、`gateway.py`、`hardware.py`、`flow.yml`、`bot.py`、`calib.py`）、`hub/`、`dash/` 与激光建图配置 `mapping/` |
| `viz/` | 仿真可视化回放与评测结果页面（`viz/site/`）及离屏渲染、时间线构建与本地服务工具（`viz/tools/`） |
| `experiments/` | 专题对照与排查目录：`phase3/`、`wm_demo/`、`mj4b/`、`diag/`、`push-fix/`、`pick-place/`、`rsi/`、`sysid/`、`wall-api/`、`inkling-multi/`、`atlas-scenes/` |
| `ops/` | 环境配置（`setup.sh`）与 Release 资产拉取（`fetch_assets.sh`） |
| `docs/` | 架构说明、实验记录、硬件标定笔记与本页图文资源（`docs/assets/`） |

---

## 当前局限与后续计划

- **推动作修复（`experiments/push-fix`）**：补齐腕部相机壳与杯子碰撞后，旧 `push` 技能靠穿模成功。新推法改为可达范围内的最低推点、外壳与相机壳落后于指垫、底盘前移补推程、同帧参照物自检；碰撞开启时三类推任务留出集成功 `33 -> 61/120`（`p = 2e-6`），误报 `36 -> 13`，推门 `14 -> 37/40`。之后推后自检又加了两条底盘位移核对（推算位移超过指令即判参照物认错；先退后进、指令合计为 0 的底盘动作也必须核对），推杯推门留出 160 局误报 `13 -> 5`，成功不变；推门转开后按颜色认回，新种子上推门认领的真成功 `24 -> 50`。杯子仍是难点：机械臂在低接触高度只能用约 60° 的斜手腕姿态，手指斜压杯壁，底盘推进受阻只走约一半；固定指领先、推前复看、底盘多推、换更陡姿态均已试过，没有稳定提升。完成其余 6 个任务的配对回归后，这套碰撞模型已设为默认（`DORA_TWIN_COLL=chassis` 恢复旧模型）。
- **按水平位置认回目标（`experiments/obs-xy`）**：两次观察的相机位姿误差会让同一物体的高度差出约 10 cm，三维匹配失败；改为失败时按同色、水平 7 cm 内唯一候选认回。按钮留出 80 局 `36 -> 73`（好 37、差 0，`p = 1.5e-11`），阀门、推、抽屉、叠木块、pick_place、find_avoid 回归无显著变化。
- **find_avoid 行驶后复看校正（`experiments/find-avoid`）**：行驶后在同一次尝试内复看并平移一次；近处看到的目标比实际远 5–7 cm，停靠点与认领范围外移 3.5 cm。留出 160 局 `81 -> 152`（`p = 1e-18`），误报 `21 -> 5`；偏差值确定后才跑的新种子 80 局 `45 -> 80`，误报 `9 -> 0`。
- **stack_blocks 越过垫块搬运（`experiments/stack-blocks`）**：放到别的东西上面时先升高再平移，放置自检改为同帧比较与下方物体的顶面高度。留出 160 局 `40 -> 62`（`p = 0.003`），认领的真成功 `0 -> 25`、误报 0（自检取顶面最低的下方物体，下降受阻不认领）；新种子单独看 `23 -> 29` 不显著。
- **drawer_pull 在移动终点找把手（`experiments/drawer`）**：推后自检原来只在把手原位找，拉开后找不到，成功几乎都不被认领；改为先到计划移动的终点找，并要求看到的位移在计划的一半到计划加 3 cm 之间。160 局认领的真成功 `8 -> 123`，误报 `5 -> 1`，成功不变。抓把手时的插入受阻，是因为伺服每次都把目标看低一点、累计偏低 3–10 cm，导致夹爪外壳撞上把手顶部；现在向下累计修正超过 2 cm 就停止校正，160 局成功 `125 -> 139`（`p = 0.003`），新种子 `60 -> 67`，阀门 `136 -> 134` 不显著。
- **孪生内自动迭代回路（`experiments/rsi`）**：打分器从零开始，每轮 20 个训练种子、按验证集收下或回滚。孪生预演模式下留出集 retry 成功率 `0.641 -> 0.748`（80 个种子时），之后与现役模型持平；只用实际尝试的反馈为 `0.688`。放回闭环（阀门 retry 留出 80 局）：现役 `67` -> 回路模型 `71`，不退步但尚不显著。在线辨识关节零位（`experiments/sysid`）闭环无提升，默认关。
- **pick_place（`experiments/pick-place`）**：抓取伺服够不着时先挪底盘、搬运路径够不着时抓着物体挪底盘、抓取点离车身太近时先后退底盘（张开的手指会撞甲板），留出 60 局 `31 -> 45`，误报 0；放置自检加了高度检查，stack_blocks 误报 `1 -> 0`。
- **硬件升级与浏览器遥操作**：原型实体机（A / B）已完成早期数据采集并拆解；后续复装优先评估换用 SO-ARM102（碳纤维臂、STS3250 舵机、85 mm 平行夹爪），并在 `viz/` 轨迹回放界面增加浏览器拖拽遥操作以采集人类对照基线与单次示教。
- **多机同场景物理协调**：将 `experiments/inkling-multi/` 从按工位隔离的独立 MuJoCo 实例扩展至单场景多臂仿真与统一 HTTP 网关调度。

---

## 详细文档

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)：三层架构、50 Hz 运动保护与安全限制、真机与仿真统一边界
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)：六轴难度协议、孪生标定数据、80 局完整消融表与失败对照排查记录
- [docs/dual-arm-demo.md](docs/dual-arm-demo.md)：实机双臂连续演示的完整操作手册（串口识别、STS3215 寄存器、B 臂扭矩上限与卡阻、读数毛刺、底盘运动学、控制框架部署与使用），脚本在 `hardware/dualarm/`
- [docs/HARDWARE_NOTES.md](docs/HARDWARE_NOTES.md)：SO-101 实机标定与肘部下垂模型（`K = 4.06 N·m/rad`）、Orange Pi + `dora` 实操注意、安全规矩、SO-ARM102 升级评估与 AIEP 简述
- [LICENSE](LICENSE)：Apache-2.0 许可证
- [NOTICE](NOTICE)：第三方资产的来源和许可证

## 引用

若本仓库的代码、数字孪生标定方法或评测基准对你的研究有所帮助，可以这样引用：

```bibtex
@misc{omarchybot2026,
  title  = {OMARCHYBOT: A CPU-Only Digital Twin and Three-Layer Mobile Manipulation Framework},
  author = {BH3GEI},
  year   = {2026},
  howpublished = {\url{https://github.com/BH3GEI/omarchybot}}
}
```
