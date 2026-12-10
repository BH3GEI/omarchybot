# Phase 3：仅靠回合结果训练的阀门关键点感知与三轮改进（`experiments/phase3/`）

本目录记录早期在旧版 MuJoCo 孪生（`sim/`，`valve` 场景）上做的一组完整对照实验：不提供任何关键点标注，只靠每局最终阀门转角结果用交叉熵方法（CEM）训练极小感知网络，再叠加冻结几何与三轮失败诊断改进，全程不改写 `core/harness/` 与 `sim/` 原代码，也不调用实体机。

## 核心结论

- **纯像素端到端失败，压缩到候选分段选择器后跑通**：在约 2600 局内，直接从像素回归关键点的 122 参数 MLP（OpenAI-ES）与 24 参数线性网络（CEM）成功率几乎一直为 0；无约束的首次 CEM 还学会了把关键点丢到图像对角线、靠看一眼的摆臂顺手把杆撞上去的作弊解。把动作空间压缩到 `perception.segment` 产生的候选分段端点后，仅用 **19 个权重**（`weights/kpnet_proposal.npy`，16 个分段特征 + 3 个抓取姿态权重），在 1680 局训练后即在 40 局随机误差留出集上达到 **34/40（85%）**、0 误报、0 次 LLM 调用。
- **三轮后续诊断持续压低误差与非正常推倒**：最初 34/40 里只有 12/40 是真正夹持转满（其余在再抓时顺手推到限位），而且在固定偏移 `--error fitted` 下只有 3/20。通过三轮针对性诊断（均只用机器人自身信号与训练种子调参）：
  - **Follow-up 1**：加入 7 cm 视觉伺服前检阈值（12.5 mm）和失败姿态回退规则，`fitted` 成功率从 `3/20` 升至 `13/20`（`p = 0.003`），但 `oblique` 回退引入了 5 次误报。
  - **Follow-up 2（配置 D）**：查明单弧止步于 40° 是 IK 随动俯仰到边，且第二次再抓常夹到阀体；加入「视觉实测棘轮 + 按剩余弧长挑再抓俯仰 + 65% 杆位再抓 + 4 cm 伺服跳变保护 + 有向铰链角自检」，纯夹持成功（clean）在 `random` 上由 `10/40` 升至 `22/40`（`p = 0.012`），在 `fitted` 上由 `1/20` 升至 `14/20`（`p < 0.001`），总成功达 `19/20`、误报 `0`。
  - **Follow-up 3（配置 GC）**：查明首抓受阻主因是闭合轴倾斜超过 `|z| > 0.6`（一指压在杆顶）且受阻后退回路径会顺手把杆扫起；加入 `tilt_max = 0.6`、受阻沿来向退回 5 cm、再抓偏移 > 40 mm 重观测以及粗网格俯仰筛选后，`random` 留出达到 **37/40（92%）**（纯夹持 `28/40`，误报 `1/40`，耗时从 `33.8 s` 降至 `23.3 s`），`fitted` 保持 **19/20（95%）**（纯夹持 `15/20`，误报 `0`）。不过相对配置 D，40/20 局留出样本上的增幅未达统计显著（`p = 0.48 / 0.25`）。

## 系统划分：哪些训练、哪些冻结

```text
腕部 RGB-D ──> [关键点网络：19 权重，CEM 训练] ──> 杠杆根部/尖端图像点 + 3D 坐标
                                                    │
                 [手写冻结规则]                      ├─ 可抓部件过滤（长 2–15 cm、离地 >= 2 cm、距相机 <= 0.6 m）
                                                    ├─ 铰链几何：枢轴=根部、轴线水平垂直于杆、目标转角 90°
                                                    ├─ 抓取与旋转：复用 harness/skills.py（分级手眼伺服 + 棘轮）
                                                    └─ 自检：按铰链预测位重看并测有向转角 >= 72° 报成功
```

- 关键代码：`kp.py`（网络与冻结几何）、`episode.py`（无世界模型、无 LLM，最多 3 次尝试）、`followup/`、`followup2/`、`followup3/`。
- 仿真真值仅用于训练奖励计算、留出计分和离线诊断，不进入任何控制决策。
- 学出的 19 个权重可直接解释：偏好高饱和、细（`ext1 -1.39`）、高（`z +1.42`）、短的分段，并将根部放在离机器人更远的一端（`Δradial +0.54`）；留出帧上中位像素误差为根部 `16 px`、尖端 `10 px`。

## CEM 训练与奖励防作弊记录

奖励函数：`min(valve°, 90)/90 + 1·[valve° ≥ 72] + 0.5·[自检与真值一致]`。训练集种子 `>= 10000`，验证集 `2000–2007`，与留出评测种子完全隔离。

| 批次 | 网络（权重数） | 算法与奖励限制 | 局数（训+验） | 结果 |
|---|---|---|---:|---|
| `es1` | 像素 MLP + spatial softmax（122） | OpenAI-ES，无限制 | 576 + 64 | 停滞（0–1/8），像素误差 >100 px |
| `cem1` | 像素线性 + spatial softmax（24） | CEM，无限制 | 624 + 16 | 验证涨到 3/8，但属于作弊：把点放对角线靠摆臂撞开阀门 |
| `cem2` | 同 `cem1` | 加可抓部件过滤 + 碰撞清零奖励 | 1440 + 48 | 严格停在 0，1440 局无一转动杠杆 |
| `cem3` | 分段选择网络（16） | 碰撞清零奖励 | 624 + 16 | 停滞（碰撞清零连正常半转也清掉了） |
| `cem4` | 分段选择 + 姿态（19） | 仅在夹爪报告夹持（`held`）时给转角奖 | 960 + 32 | 找到杠杆（51/81 px），但根尖顺序颠倒 |
| `cem5` | 从 `cem4` 热启动（19） | 同上，缩小搜索方差 | 720 + 24 | 验证达 7/8，像素误差 16/9 px，取第 15 代作最终权重 |

## 留出评测汇总（成功 = 真值转角 `>= 72°`，Wilson 95% 区间）

说明：「纯夹持成功（clean）」要求最终转角 `>= 72°` 且其中至少 `72°` 是在夹爪明确夹持杠杆期间获得（剔除松手回落后顺手推上去的局）。

| 方法 / 配置 | 误差与种子 | 成功 `>= 72°` | 纯夹持成功 | 误报 | 自检一致 | 单局墙钟 |
|---|---|---:|---:|---:|---:|---:|
| 基线（旧 `harness` `memory`，LLM 打桩） | `random`，8–47 | 25/40 (62%) [47–76] | —（指令代理 23/40） | 4 | 36/40 | ~150 s |
| 未训练随机权重对照（`init0`） | `random`，8–47 | 0/40 (0%) [0–9] | 0/40 | 0 | 40/40 | — |
| 初始 CEM 网络 + 全局 `side`（`fu_old`） | `random`，8–47 | 34/40 (85%) [71–93] | 12/40 (30%) | 0 | 38/40 | 8.7 s |
| Follow-up 1：`ap2` + 回退 + 7 cm 前检（`fu_ap2s`） | `random`，8–47 | 33/40 (82%) [68–91] | 10/40 (25%) | 3 | 37/40 | 13.5 s |
| Follow-up 2：`V`（仅修有向自检） | `random`，8–47 | 35/40 (88%) [74–95] | 10/40 (25%) | 2 | 38/40 | — |
| Follow-up 2：`D`（实测棘轮 + 65% 再抓等） | `random`，8–47 | 34/40 (85%) [71–93] | 22/40 (55%) | 3 | 32/40 | 33.8 s |
| Follow-up 3：`GC`（加 `tilt_max` + 受阻退回 + 粗筛） | `random`，8–47 | **37/40 (92%)** [80–97] | **28/40 (70%)** | **1** | **37/40** | **23.3 s** |
| 初始 CEM 网络（`fu_old`） | `fitted`，8–27 | 3/20 (15%) [5–36] | 0/20 | 0 | 20/20 | 8.3 s |
| Follow-up 1（`fu_ap2s`） | `fitted`，8–27 | 13/20 (65%) [43–82] | 1/20 | 5 | 15/20 | 23.5 s |
| Follow-up 2（`D`） | `fitted`，8–27 | 19/20 (95%) [76–99] | 14/20 (70%) | 0 | 19/20 | 42.7 s |
| Follow-up 3（`GC`） | `fitted`，8–27 | **19/20 (95%)** [76–99] | **15/20 (75%)** | **0** | **20/20** | **34.8 s** |

真值关键点诊断对照（非可比成绩）：把仿真真实杆端点直接喂给同一套冻结几何，`oblique` 仅得 `18/40`、`side` 仅得 `16/40`，低于训练网络（`34/40`），原因是可见分割端点配合这套技能比落在相机盲区边缘的真实端点更稳。

## 实验教训与已知局限

1. **逐场景姿态策略实际上没有靠 CEM 学出来**：`ap2` 在所有 60 局上都收敛到固定顺序 `side > oblique > steep`，与手工排序完全相同；`fitted` 性能跃升真正来自 7 cm 伺服前检与失败回退两条基于机器人信号的规则（7 cm 偏移规律最初是在分析 `fitted` 失败局时发现的，仅 12.5 mm 阈值在训练种子上拟合）。
2. **仅靠物理信号区分不了「夹在阀体上」**：第二次再抓夹到阀体时，`holding` 仍为真且夹爪刻度落在正常区间，无法检测，只能靠改抓 65% 杆位规避。
3. **固定偏移 `fitted` 泛化估值偏乐观**：`fitted` 只有一组固定关节偏置，20 局仅差观测微扰；开发用的 `sd = 0.09` 大随机偏移集（配置 `D` 为 `15/24` 成功、`12/24` 纯夹持）更能反映对未知标定误差的鲁棒性。
4. **配置 GC 留存一处未修 bug**：在重观测后的再抓里，若偏移仍超过 40 mm，`far_shift` 异常未正确转为 `target_lost`，在留出种子 40 上造成唯一一例 `D -> GC` 退步（留作冻结实验记录，未二次重跑留出集）。另外，过冲 15° 顶到限位的技巧依赖当前孪生球阀的硬止挡，实机带棘齿阀门尚未验证。

## 常用复现命令

在仓库根目录激活 `.venv` 后，将 `core/` 与 `sim/` 加入 `PYTHONPATH`（或从 `core/` 下引用 `../experiments/phase3/`）：

```bash
source .venv/bin/activate
export AISLE_SRC="$PWD/third_party/aisle/src"
export PYTHONPATH="$PWD/core:$PWD/sim:$PWD/experiments"

# CEM 训练（分段候选网络）
python experiments/phase3/train_cem.py --net proposal --reward held --tag cem4 --gens 20 --pop 24 --k 2 --elite 6 --sigma0 1.0 --min-sigma 0.1 --workers 8
python experiments/phase3/train_cem.py --net proposal --reward held --tag cem5 --init-mu experiments/phase3/out/train/cem4/mu_g020.npy \
  --gens 15 --pop 16 --k 3 --elite 4 --sigma0 0.5 --alpha 0.5 --min-sigma 0.2 --seed 5 --workers 8

# 初始网络与基线评测
python experiments/phase3/eval.py --theta experiments/phase3/weights/kpnet_proposal.npy --seeds 8-47 --error random --attempts 3 --tag ours_random
python experiments/phase3/baseline_memory.py
python experiments/phase3/baseline_run.py --seeds 8-47 --llm stub --error random --tag eval_random
python experiments/phase3/summarize.py experiments/phase3/out/eval/*.jsonl

# Follow-up 1 / 2 / 3 汇总
python experiments/phase3/followup/summarize2.py experiments/phase3/out/eval/fu_*_random.jsonl experiments/phase3/out/eval/fu_*_fitted.jsonl
python experiments/phase3/followup2/summarize3.py experiments/phase3/out/eval/fu_ap2s_random.jsonl experiments/phase3/out/eval/fu2_V_random.jsonl experiments/phase3/out/eval/fu2_D_random.jsonl
python experiments/phase3/followup3/summarize4.py experiments/phase3/out/eval/fu2_D_random.jsonl experiments/phase3/out/eval/fu3_GC_random.jsonl
```
