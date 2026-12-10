---
name: omarchybot-robot
description: 在实体机（Orange Pi + 两条 SO-101 机械臂 + 三轮全向底盘，STS3215 舵机）上做任何操作、调试、演示或跑任务之前加载。凡是涉及机械臂、底盘、舵机串口、dora 数据流、hub-control、core/harness 真机路径、/tmp/dora_stop 的工作都适用。规定了必须先做的前检、操作入口和不能碰的红线。
---

# omarchybot 实机操作

完整手册：`docs/dual-arm-demo.md`。这里只写**必须遵守的流程和红线**。遇到这里没写的情况，就停下来问人，不要猜。

## 什么时候用

- 要让实体机上的机械臂或底盘动（哪怕只动一个关节）。
- 要在实体机上部署或启动 `hardware/deploy.py`、`hardware/hub/control/ctl.sh`、`core/harness/real_probe.py`。
- 要读舵机状态、排查串口或 dora 报错。
- 只在 MuJoCo 孪生上跑（`sim/server.py`、`core/suite.py`、`SimEnv`），**不需要**这份 Skill。

## 动手前必须做（每次都做，按顺序）

1. **连上机器人。** 主机、用户和端口由使用者提供（`<ROBOT_HOST>`、`<SSH_USER>`），仓库里不存。连上后执行 `uptime; ls /dev/serial/by-id/`。
2. **找 Python。** 按 `docs/dual-arm-demo.md` 0.1 节第 2 步，找到同时能 `import scservo_sdk, serial, cv2, numpy` 的解释器，记为 `<PY>`。
3. **拷脚本，跑前检。**
   ```bash
   scp <SSH_OPTS> -r hardware/dualarm <SSH_USER>@<ROBOT_HOST>:~/dualarm
   ssh <SSH_OPTS> <SSH_USER>@<ROBOT_HOST> 'cd ~/dualarm && <PY> preflight.py; echo exit=$?'
   ```
   只有 `RESULT: ALL PASS` 和 `exit=0` 才能继续。有 `[FAIL]` 就查 `docs/dual-arm-demo.md` 0.2 节对应的那一行，照着处理。`preflight.py` 只读，不会让任何东西动。
4. **串口按 USB 序列号指定，绝不猜。** 用 `/dev/serial/by-id/usb-1a86_USB_Single_Serial_<序列号>-if00`，不用 `/dev/ttyACM*`（编号每次开机都可能变）。两块臂板都会回应 ID 1–6，"第一个回应 ID 1 的口"可能是另一条臂。用环境变量 `ARM_A_PORT` / `ARM_B_PORT`（`hardware/dualarm`），或 `ARM_PORT` / `BASE_PORT`（框架）。底盘板回应 ID 7–9（还有云台 10–11）。
5. **确认没有人在活动范围内。** 两臂前后左右各约 50 cm。看不到现场时，用腕部相机拍一张：折叠位时应该只看到天花板。

## 操作入口

| 目的 | 命令（在机器人上的 `~/dualarm`） | 成功的标志 |
|---|---|---|
| 只读状态 | `<PY> arm_state.py` | 12 行，`err` 都是 0 |
| 单关节能不能动 | `<PY> joint_probe.py A\|B <ID> <±≤150>` | `MOVES`；`STALLED` 表示卡住，见红线 2 |
| 双臂小幅试跑 | `<PY> dual_show.py 15 0.4 12 AB` | JSON 里 `why: done`，12 个 `torque` 都是 0 |
| 双臂 600 秒 | `mkdir -p /tmp/dual && PY=<PY> setsid nohup bash run_show.sh 600 1.0 >/tmp/dual/runner.out 2>&1 </dev/null &` | `/tmp/dual/show.out` 最后是 `EXIT 0`，`why: done` |
| 停止 | `touch /tmp/dora_stop` | 2 秒内回到起始位，扭矩关闭 |
| 强制关扭矩 | `<PY> arm_state.py --torque-off` | 12 行 `torque` 都是 0 |

走框架（详见手册第 7 节）：

- **旧版 dora-control**：
  ```bash
  cd hardware && ln -sf ../core/core.py ../core/demo.py ../core/kin.py .
  PYTHONPATH=../core python3 deploy.py A
  ./b up A 180
  ./b s
  ```
  之后用 `./b j|g|goto|v|stop` 发动作。机器人连接信息由环境变量 `DORA_FRP_HOST`、`DORA_PORT_A`、`DORA_SSH_PASS` 提供。
- **hub-control**：
  ```bash
  python3 hardware/hub/control/deploy.py A --build
  # 以下在机器人上执行
  ~/hub-control/ctl.sh up
  ~/hub-control/ctl.sh start sim A        # 先用假硬件跑一遍
  ~/hub-control/ctl.sh stop sim
  ~/hub-control/ctl.sh start real A
  ~/hub-control/ctl.sh stop real          # 用完停掉
  ```
  脚本用 `hub_client.Robot().go({...})` 发指令。
- **任务层**：先在孪生上跑通，再按 `core/harness/README.md` 的"First real-robot session"一节，在机器人上依次执行 `real_probe.py state`、`snap`、`grip`、`survey`。
- **同一台车同一时间只能有一个控制者**：dora flow、hub-control、`dual_show.py`、`newbot` 工具、`dora_motion.py` 互相排斥。启动一个之前先停掉其他的。

## 红线

1. **B 臂扭矩上限陷阱。** B 臂开机后 RAM 扭矩上限（地址 48）可能只有 100（10%），扭矩开着，关节跟不上目标。`dual_show.py` 启动时会读出原值，临时写成 `{1:120, 2:220, 3:180, 4:120, 5:120, 6:500}`，退出时写回原值。自己写的控制代码也必须这样：**读原值 → 设运行值 → 退出时恢复**。不要设得比这组值更高。
2. **卡住的关节不硬顶。** 负载一直贴在扭矩上限、位置却不动（`joint_probe.py` 输出 `STALLED`），就把这个关节的幅度设为 0，让它原地保持。**不要**加大扭矩上限去推，会烧舵机或掰断东西。我们的 B 臂 j3、j5 就是这样处理的，原因还要到现场查。
3. **温度、电压读数有毛刺。** 会出现单次读到 150°C 或 11.0 V，甚至连续两秒都是错值。所以不能读到一次超限就停：先对同一个舵机连读 3 次取中位数，并且连续 3 秒（至少 2 次）都超限才停机。真实温度上升远没有这么快，不会漏掉真正的过热。阈值：温度 55°C，电压 10.5 V。
4. **双臂防撞。** 两臂都以开机时读到的折叠位为起点，只叠加偏移量，不用固定的绝对角度。肩部偏航 j1 的幅度要小（A 臂 ±250 tick，B 臂单向 0..+200）；大动作放在竖直平面内（j4/j5/j6）。B 臂比 A 臂晚半个周期，两臂不会同时伸到最远。所有目标都钳在 EEPROM 限位内 15 tick。先 0.4 倍试跑 1 个周期，对比单臂和双臂的负载，确认没有多出来的负载尖峰，再跑全幅。详见手册 4.4 节。
5. **底盘。** 轮子 ID 7–9，工作在速度模式（地址 33 = 1，写在 EEPROM 里）。速度写地址 46，第 15 位是符号位。车身速度到轮速的换算是 `hardware/kinematics.py` 的 `wheel_tick_rates`。限速：平移 ≤ 0.1 m/s，旋转 ≤ 0.3 rad/s；每条指令最长 3 秒，到时自动停。试动时用 ≤ 0.03 m/s、1 秒，先把车架空。急停方法：
   - `./b stop A`，或 hub-control 的 `stop` 工具；
   - 机器人键盘按 Esc 或空格（hub-control 的 `estop.py` 会锁存急停）；
   - `ctl.sh stop real`；
   - 写轮子扭矩 0（地址 40 = 0）。

   **不是任务明确要求，不要给底盘上扭矩。** `hardware/dualarm` 里的脚本从不打开底盘板（只读的 `preflight.py` / `probe_ports.py` 只做 ping）。
6. **结束必须收尾并读回确认。** 两臂回到起始的折叠位 → 12 个舵机写扭矩 0 → `arm_state.py` 读回，确认 12 行 `torque` 都是 0 → `pgrep -af "dual_show|cam_rec"` 没有残留进程 → 不留定时任务。中途断电导致不在折叠位时，请现场的人用手推回去，不要用程序去"找回"折叠位。
7. **别人要求停，就停。** `/tmp/dora_stop` 存在、有不认识的进程或登录、或者机器人刚被断过电，都说明可能有人在现场叫停。不要删别人的停机文件，不要杀别人的进程，先问清楚。
8. **不要用 `kill -9` 停控制进程**，它不会走收尾流程，舵机会一直带着扭矩。用 `touch /tmp/dora_stop` 或者 `kill <PID>`（SIGTERM）。
9. **不写 EEPROM**（地址 < 40 的配置区，需要解锁地址 55）。唯一的例外是框架第一次下发底盘速度时，会把轮子设成速度模式。
10. **公开仓库里不写主机地址、端口、密码、跳板机名和个人路径**，统一用 `<ROBOT_HOST>` 这类占位符。
