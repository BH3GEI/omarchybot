# MuJoCo 数字孪生（`sim/`）

本目录用真实控制代码（`core/core.py` 的 `Controller` 与 `core/kin.py` 的安全检查/IK）驱动 B 机的 MuJoCo 数字孪生。HTTP 接口与实机网关（`:8877`）完全一致，设置 `DORA_SIM` 后 `hardware/bot.py`、`core/valve_bot.py` 和所有技能无需改动即可直接运行。

在仓库根目录安装好环境（`ops/setup.sh`）后运行：

```bash
source .venv/bin/activate
export AISLE_SRC="$PWD/third_party/aisle/src"

python sim/server.py --scene valve --error fitted        # 可选场景：valve tabletop faucet empty
DORA_SIM=http://127.0.0.1:8877 hardware/b goto B 0.24 0.03 0.20 p=.35
curl http://127.0.0.1:8877/sim/truth                     # 仿真真值：物体位姿、阀门角、真实 TCP、夹爪接触
curl http://127.0.0.1:8877/sim/view.jpg                  # 第三人称画面（仅孪生提供）
```

## 建模与参数说明

- **机械臂**：基于 AISLE 提供的官方 SO-101 URDF，舵机按 STS3215 位置模式模拟（目标速度、加速度斜坡、扭矩开关与夹爪接触堵转）。
- **腕部相机**：采用标定得到的 Gemini 335 内参与 `valve_calib.json` 外参，相对解析地面深度验证误差在 `1 mm` 以内。
- **误差模式（`--error`）**：
  - `none`：几何与 `kin.py` 完全一致；
  - `fitted`：加载 `truth_B.json` 中的隐含关节零位误差（由 `fit_truth.py` 拟合 46 帧实机地面深度，留出误差由 `39.5 mm` 降至 `11.9 mm`，仅基于地面数据，不是完整真标定）；
  - `random`：每个种子在 `j2–j4` 上采样 `N(0, 0.04 rad)`。技能评测须使用 `fitted` 或 `random`，不用 `none`。
- **场景道具**：来自 NVIDIA SimReady（CC-BY-4.0），经 `usd2mjcf.py` 转换为 MJCF 放在 `sim/assets/simready/`。
- **仿真速率**：外部脚本用默认的 `--rate 1`；`--rate 0` 虽然跑得最快，但客户端间隔按墙钟算，会触发控制器的 8 s 自动收臂规则。

## 五项实机数据标定（2026-11-15，各脚本直接打印实机与孪生对照）

- **B 机夹爪（`twin.real_jaws`、`jaw_tips.py`、`jaw_check.py`）**：基于 84 帧真实腕部图测量白色指尖位置建模，指尖像素误差从原始 URDF 的 `129 / 203 px` 降至 `12 / 12 px`（实机抖动 IQR `9–12 px`）。指尖在 URDF TCP 后方 `2.7 cm`，沿 `tcp -y` 闭合，抓取中心 `(0.002, 0.003, -0.037) m`（实机测量 `(0, 0.003, -0.036) m`）；`core/harness/geom.GRIPPER` 同步使用同一组数字。
- **底盘打滑（`fit_base.py`、`base_B.json`、`server.Twin(slip=none|nominal|random|drag)`，默认 `nominal`）**：拟合自 18 次移动与激光雷达 ICP 真值。实际转向约为里程计的 `0.79` 倍，直行附加 `12.9°/m` 随机航向噪声；转向中位误差从 `4.1°` 降至 `1.7°`（留一 `2.6°`），平移保持 `1.2 cm`。`drag` 档按拖线工况拟合（里程计 `0.279 m` 实走 `0.22 m` 并偏航 `+18.5°`，倒车不加偏航）。
- **肘部下垂（`twin.Sag`、`fit_sag.py`、`sag.json`）**：舵机仅对编码器闭环，连杆额外下垂 `torque / K`（`K = 4.06 N·m/rad`，机械硬限位 `A: 3077`、`B: 3076`）。对比 6 个视角顶限位与悬空帧（相差 `6.0°`），离限位帧误差由 `6.0°` 降至 `1.8°`，顶限位帧维持 `0.4°`。
- **A 机机身（`twin.a_body`）**：按 B 机头部画面测量建模，顶板 `0.32 m`、侧舱 `0.26 m`（实测臂基高 `0.263 m`），阀门固定在顶板上。
- **室内房间（`room.py`、`room_B.json`，场景 `room`）**：由实机融合激光地图重建墙体、窗台（高 `0.145 m`）、箱柜与地面杂物，模拟激光 `100%` 落在真图 `10 cm` 内（中位 `2.2 cm`）。

已知未决项：房间物体高度按类别估算；拖线偏航符号未标定；A 机孪生（`newbot_twin`）含下垂与硬限位，不含底盘打滑（其底盘不移动）。

## 机载守护栈的孪生适配（`newbot_twin.py`）

`newbot_twin.py` 在普通主机上原样运行 `core/tools/newbot/robot` 中的机载代码：`dora_motion.py`（50 Hz 守护进程，接假 STS3215 总线）、`dora_grasp.py` 与 `vservo.py`，只替换相机快照端点（`:8890/snap.npz`）和路径环境变量（`HOME`、`DORA_TMP`、`DORA_GEOM`）。

```bash
sim/run_twin.sh [--valve x,y,yaw] [--error random --seed N] [--loose]
python sim/sweep.py sim/out/newbot DESC=0.030,0.035,0.040 30
DORA_DATA=twin python hardware/judge.py pull A && DORA_DATA=twin python hardware/judge.py run A
DORA_DATA=twin python hardware/judge.py truth A
DORA_DATA=twin python hardware/judge.py certify A data/twin/A/labels_truth.json
DORA_DATA=twin python hardware/gate.py A CANDIDATE BASELINE
```

- **几何处理**：A 机实机标定（`rkin_geom.json`）在 URDF 上非物理，孪生保留 A 机关节与相机外参，直接把指尖放在 A 机腕部图像实测像素位置（镜头前 `8 cm`），在 96 个真实悬停位姿下恰位于杠杆上方 `3.5 cm`，活动指随夹爪联动并在刻度 `2042` 处与固定指接触。控制器侧故意保留带误差的 `rkin.G_TCP` 和 `2° / 1 cm` 相机误差以匹配实机。
- **负载与真值**：各关节负载按 172 帧实机静载样本缩放（`fit_load_A.py`，`j3` 符号取反）；仿真真值每 `0.25 s` 写入 `dora-loop/twin_truth.jsonl`。
