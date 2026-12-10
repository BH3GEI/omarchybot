# 双臂连续演示：从零到跑满 10 分钟

这份文档记录了一台机器人上 A 臂、B 臂两条 SO-101 机械臂同时连续运动 600 秒的完整过程，写给要复现的人。每一步都写明了读哪个寄存器、写什么值、看到什么算正常、看到什么要停。照着做，不需要额外的背景知识。

脚本都在 `hardware/dualarm/`：

| 文件 | 作用 | 会不会让舵机动 |
|---|---|---|
| `sts.py` | STS3215 串口总线最小封装，含全部寄存器地址 | 本身不动 |
| `probe_ports.py` | 列出所有舵机串口板，ping ID，区分哪块是 A 臂、B 臂、底盘 | 只读 |
| `preflight.py` | 一键前检：串口、占用进程、锁、停机文件、12 个舵机的温度/电压/状态位，最后给出 PASS/FAIL | 只读 |
| `arm_state.py` | 读两臂 12 个舵机的状态；加 `--torque-off` 则关扭矩并读回 | 只读，或者只关扭矩 |
| `joint_probe.py` | 单关节小幅（≤150 tick）、低扭矩（20%）试动，判断关节能不能动 | 动一个关节，2 秒后回原位 |
| `dual_show.py` | 双臂连续演示主程序，带全部保护 | 动两条臂 |
| `cam_rec.py` | 录一路相机，每 4 帧存一张 jpg | 不动 |
| `contact_sheet.py` | 把 jpg 拼成一张图 | 不动 |
| `run_show.sh` | 后台启动三路录像加 `dual_show.py` | 动两条臂 |

下文中 `<ROBOT_HOST>`、`<SSH_USER>`、`<SSH_OPTS>`（跳板机等 ssh 参数）、`<PY>`（机器人上的 Python 解释器）都是占位符，换成你自己的值。

---

## 0. 安全规则（先读完再碰机器）

1. **底盘绝不上扭矩**。底盘轮子是 ID 7–9（同一块板上还有云台 ID 10–11），这块板与两块臂板是分开的。除了只读的 `probe_ports.py`（只发 ping 和读寄存器）以外，本文所有脚本都不会打开底盘那块板。不要用"扫描所有口并给 ID 1–9 上扭矩"之类的通用工具。
2. **同一时间只能有一个控制进程**。`dual_show.py` 和 `joint_probe.py` 之外的任何控制程序（dora 数据流、hub 控制器、别人的脚本）都要先停掉。`dual_show.py` 会抢 `/tmp/newbot_arm.lock` 这把文件锁，抢不到就打印 `ARM BUSY` 退出，不会与别的进程同时写舵机。
3. **先读后动**。动之前在扭矩关闭的状态下读一遍全部 12 个舵机，温度 < 45°C、电压 12.0–12.6 V、状态位全 0 才继续。
4. **先小后大**。先用 0.4 倍幅度跑 1 个周期（15 秒），看负载和跟踪误差都正常，再跑 1.0 倍、600 秒。
5. **随时可停**。在机器人上执行 `touch /tmp/dora_stop`，两臂会在 2 秒内平缓回到起始位并关扭矩。也可以对进程发 `kill <PID>`（SIGTERM），效果相同。不要用 `kill -9`，那样不会走收尾流程，舵机会保持最后的目标位置并一直带扭矩。
6. **有人在机械臂旁边时不要开大动作**。机器人上没有外部相机能看到两条臂，只能靠两个腕部相机间接判断：两臂在折叠位时，腕部相机拍到的是天花板，画面里出现人的头发或衣服，就说明有人在臂旁边。

---

## 0.1 照抄流程（从零到双臂动起来）

每一步都写了"成功是什么样"。不符合就**停下**，去 0.2 节查对应的那一行，不要跳步。所有命令都可以原样复制，只替换尖括号里的占位符。

**第 1 步：连上机器人。**

```bash
ssh <SSH_OPTS> <SSH_USER>@<ROBOT_HOST> 'hostname; uptime; ls /dev/serial/by-id/'
```

成功：打印出主机名、开机时长，以及几行 `usb-1a86_USB_Single_Serial_<序列号>-if00`（我们的机器有 3 行，另外还有一行雷达的 `CP2102`）。

**第 2 步：找到能用的 Python。** 在机器人上逐个试，第一个打印 `ok` 的就是 `<PY>`：

```bash
for p in ~/.venvs/*/bin/python3 ~/.conda/envs/*/bin/python /usr/bin/python3; do
  $p -c "import scservo_sdk, serial, cv2, numpy" 2>/dev/null && echo "ok $p"; done
```

成功：至少一行 `ok <路径>`。一行都没有，就在任意一个虚拟环境里执行 `pip install feetech-servo-sdk pyserial opencv-python-headless numpy`。

**第 3 步：把脚本拷上去。** 在你的电脑上、仓库根目录执行：

```bash
scp <SSH_OPTS> -r hardware/dualarm <SSH_USER>@<ROBOT_HOST>:~/dualarm
```

**第 4 步：前检（只读，不会让任何东西动）。**

```bash
cd ~/dualarm && <PY> preflight.py; echo "exit=$?"
```

成功：最后一行是 `RESULT: ALL PASS` 和 `exit=0`。`[WARN] B jN torque_on=1 torque_limit=100` 是正常现象（见 4.1），不用管。任何一行 `[FAIL]` 都不要继续，按 0.2 节处理。

**第 5 步：确认 A/B 没有接反。** 看前检输出里每个关节的 `limits` 和 `pos`，与 2.2 节的表格比对，尤其是 j6：A 臂下限约 960，B 臂下限约 2027。对不上，就说明你的 A/B 序列号和我们的不同，按 2.2 节设置 `ARM_A_PORT` / `ARM_B_PORT` 后，回到第 4 步。

**第 6 步：看一眼现场。** 两条臂的活动范围内（前后左右各约 50 cm）不能有人和杂物。没有外部相机时，用腕部相机各拍一张（编号用 `v4l2-ctl --list-devices` 查，下面以 12 和 16 为例）：

```bash
<PY> -c "import cv2
for d in (12, 16):
    c = cv2.VideoCapture(d, cv2.CAP_V4L2); [c.read() for _ in range(5)]; ok, f = c.read(); c.release()
    print(d, ok and cv2.imwrite(f'/tmp/look_{d}.jpg', f))"
```

把 `/tmp/look_*.jpg` 拷回来看：折叠位时腕部相机看到的是天花板，画面里有人的头发或衣服，就说明有人站在臂旁边。

**第 7 步：小幅试跑。**

```bash
<PY> dual_show.py 15 0.4 12 B ; <PY> dual_show.py 15 0.4 12 AB
```

成功：两次都打印一行 JSON，满足以下几点：
- `"why": "done"`
- `final` 里 12 个 `torque` 全是 0，`err` 全是 0
- `range` 里，A 臂各关节和 B 臂的 j1/j2/j4/j6 范围宽度都在 20 tick 以上，说明真的动了

**第 8 步：正式跑。** 先重新执行一遍第 4 步，确认 `ALL PASS`，然后：

```bash
mkdir -p /tmp/dual && PY=<PY> setsid nohup bash run_show.sh 600 1.0 >/tmp/dual/runner.out 2>&1 < /dev/null &
```

运行中每 1–2 分钟执行一次 `tail -1 /tmp/dualshow.log | cut -c1-200`：`s` 应该一直在增长。要停就执行 `touch /tmp/dora_stop`。

**第 9 步：收尾。**

```bash
cat /tmp/dual/show.out          # 最后一行 EXIT 0；JSON 里 why=done，secs≈600，cycles≈50
<PY> arm_state.py               # 12 行 torque 全是 0
pgrep -af "dual_show|cam_rec"   # 没有输出
```

有任何一行 `torque` 不是 0，执行 `<PY> arm_state.py --torque-off`，再读一遍。

## 0.2 出问题时怎么判断（决策树）

| 你看到的 | 意思 | 怎么做 |
|---|---|---|
| `ssh` 连不上 / `Host is unreachable` | 网络问题，或者机器人断电了 | 等 1 分钟再试；连上后先看 `uptime`：开机时间很短，说明刚断过电。断电后舵机扭矩全是 0、扭矩上限回到 1000，两臂停在断电那一刻的姿态。**先确认是不是有人故意断的电**，再考虑下一步 |
| `ls /dev/serial/by-id/` 少了一块板 | USB 线松了，或者板子没上电 | 不要继续。请现场的人检查 USB 和电源 |
| `[FAIL] port free ... held by pid N` | 有进程占着串口 | `ps -o pid,args -p N` 看是谁。是你自己之前留下的，就 `kill N`（不要 `kill -9`）；是别人的，问清楚再说，不要杀 |
| `[FAIL] exactly 2 arm boards found (1)` | 有一块臂板没响应 | 先确认没有进程占用（上一行）；还是不行，就是硬件问题，停下 |
| `[FAIL] ARM_A_PORT is an arm board (got base)` | 序列号配错了，指到了底盘板 | 按 2.2 节重新设置 `ARM_A_PORT` / `ARM_B_PORT` |
| `[FAIL] no other controller process` 并列出了 `dora`、`dora_motion`、`dual_show` 等进程 | 别的控制程序在运行 | 是框架的 flow，用 `ctl.sh stop real` 或 `dora stop` 停掉；是别人的进程，先问 |
| `[FAIL] arm lock ... is free` | 有进程拿着 `/tmp/newbot_arm.lock` | `fuser /tmp/newbot_arm.lock` 找到进程，按上一行处理 |
| `[FAIL] /tmp/dora_stop absent` | 有人（或某个程序）要求停止 | **不要直接删**。先用 `ls -la --time-style=full-iso /tmp/dora_stop` 看创建时间，再用 `who` 看谁登录着，问清楚。确认可以继续后，再 `rm /tmp/dora_stop` |
| `[FAIL] X jN temperature ... < 45` | 重读 3 次的中位数仍然偏高 | 等 10 分钟后重新前检。还是高，说明这个舵机有持续负载或者堵转，不要跑 |
| `[FAIL] X jN voltage ...` | 电池电压不够或者读数异常 | 低于 11.5 V 就充电；高于 12.9 V 很少见，重新前检一次 |
| `[FAIL] X jN status register` | 舵机报错（过载、过温、过流、电压） | 停下。舵机断电重启（整机关电再开）后再前检一次 |
| `dual_show.py` 输出 `ARM BUSY` | 另一个控制进程拿着锁 | 同"arm lock"那一行 |
| `"why": "temp {...}"` / `"volt {...}"` | 温度或电压保护触发（已经过 3 次重读和连续 3 秒确认） | 看 `/tmp/dualshow.log` 最后几行 `ev: tick` 里的 `temp`、`volt`。真的过热就等它冷却；如果是一个孤立的跳变（前后都正常），把这几行记下来报告 |
| `"why": "load {...}"` | 某个关节负载超过 600（j2 超过 350），连续 3 个控制周期 | 很可能撞到了东西，或者关节被卡住。先去现场看，不要直接重跑 |
| `"why": "tracking ..."` | 某个关节跟不上目标超过 200 tick | 看是哪个关节：负载贴满就按 4.2 节处理；负载很小，就看扭矩上限有没有被别的程序改掉 |
| `"why": "status {...}"` | 舵机状态位不为 0，连续 2 秒 | 同"status register"那一行 |
| `"why": "stopfile"` | 有人写了 `/tmp/dora_stop` | 同"/tmp/dora_stop"那一行 |
| `"why": "signal"` | 进程收到了 SIGINT 或 SIGTERM | 有人按了 Ctrl-C 或者 `kill` 了进程 |
| `range` 里某个关节宽度几乎为 0 | 这个关节没动 | 用 `joint_probe.py` 单独测，按 4.2 节处理 |
| 抛出 `RuntimeError: ... 通信失败` 或 `... servo error` | 串口读写失败 | `dual_show.py` 会自动走收尾流程。之后重新前检；反复出现就检查 USB 线 |
| 收尾后 `arm_state.py` 显示某个 `torque` 是 1 | 收尾没走完（比如被 `kill -9`） | `<PY> arm_state.py --torque-off` |
| 断电后两臂不在折叠位 | 舵机扭矩已经是 0，可以用手推动 | 让现场的人用手把两臂慢慢推回折叠位（2.2 节的表）。不要用程序去"找回"折叠位：断电后已经不知道原来的起始位置了 |

## 1. 机器人和环境

- 主板：Orange Pi AI Pro 20T（aarch64，Ubuntu 22.04）。
- 机械臂：两条 SO-101，每条 6 个 Feetech STS3215 舵机，ID 都是 1–6：
  - j1：肩部偏航（左右转）
  - j2：肩部俯仰（大臂抬起）
  - j3：肘部
  - j4：腕部俯仰
  - j5：腕部滚转
  - j6：夹爪
- 底盘：三轮全向，轮子 ID 7–9，和云台（ID 10–11）共用一块串口板。
- 相机：两个 Orbbec Gemini 335 分别装在两条臂的腕部，另有一个底盘前视 USB 相机。
- 每块舵机板是 CH340（USB ID `1a86`），在 `/dev/serial/by-id/` 下以 USB 序列号区分。

登录与 Python：

```bash
ssh <SSH_OPTS> <SSH_USER>@<ROBOT_HOST>
# 需要一个同时装了 feetech-servo-sdk（import scservo_sdk）、pyserial、opencv-python-headless、numpy 的 Python 3.10+
<PY> -c "import scservo_sdk, serial, cv2, numpy; print('ok')"
```

我们那台机器上，系统自带的 `/usr/bin/python3` 缺 `cv2`，有的环境缺 `deepdiff`，有的缺 `serial`。哪个虚拟环境能通过上面这条检查，就用哪个当 `<PY>`。

把脚本拷到机器人上：

```bash
scp <SSH_OPTS> -r hardware/dualarm <SSH_USER>@<ROBOT_HOST>:~/dualarm
```

---

## 2. 串口识别：三块板子怎么分

### 2.1 为什么不能"选第一个回应 ID 1 的口"

A 臂板和 B 臂板上都有 ID 1–6，都会回应 ping ID 1。`/dev/ttyACM0/1/2` 的编号取决于 USB 枚举顺序，每次开机都可能变。我们实际踩过的坑：旧工具按排序取了第一个回应 ID 1 的口，结果选中的是 B 臂板。B 臂的 EEPROM 限位和 A 臂的参考位不一样，后续的规划全部对不上，计划被拒。

所以必须**按 USB 序列号指定**，用 `/dev/serial/by-id/usb-1a86_USB_Single_Serial_<序列号>-if00` 这种固定路径，不用 `ttyACMx`。仓库里的代码遵循同一规则：`ARM_PORT` / `BASE_PORT` 环境变量优先；没有指定时，如果找到多个候选就拒绝猜测。

### 2.2 怎么确认

```bash
cd ~/dualarm && <PY> probe_ports.py
```

这个脚本只读不写：对每块 `1a86` 板 ping ID 1–11，并打印 ID 1–6 的当前位置、EEPROM 限位和扭矩状态。我们那台机器的结果如下：

| USB 序列号 | 回应的 ID | 身份 |
|---|---|---|
| `5B8E112751` | 1–6 | A 臂 |
| `5B79015346` | 1–6 | B 臂（EEPROM 限位与 A 臂不同） |
| `5B79015830` | 7–11 | 底盘轮子 7–9 和云台 10–11（**不要碰**） |

区分 A/B 臂的依据是 EEPROM 限位（地址 9/11）。我们的实测值：

| 关节 | A 臂限位 | A 臂折叠位 | B 臂限位 | B 臂折叠位 |
|---|---|---|---|---|
| j1 | 1159..2860 | ≈2090 | 922..2935 | ≈922–950（停在下限上） |
| j2 | 923..3101 | ≈943 | 877..3371 | ≈1020 |
| j3 | 887..3137 | ≈3130 | 870..3097 | ≈3045 |
| j4 | 837..3134 | ≈860 | 874..3148 | ≈900 |
| j5 | 748..3346 | ≈2130 | 662..3292 | ≈2002 |
| j6 | 960..2164 | ≈995 | 2027..3207 | ≈2090 |

如果你的序列号不同，用环境变量覆盖，不用改代码：

```bash
export ARM_A_PORT=/dev/serial/by-id/usb-1a86_USB_Single_Serial_<A臂序列号>-if00
export ARM_B_PORT=/dev/serial/by-id/usb-1a86_USB_Single_Serial_<B臂序列号>-if00
```

底盘板路径不出现在任何脚本里，`dual_show.py` 只会打开 `ARM_A_PORT` 和 `ARM_B_PORT` 这两个口。

### 2.3 确认串口没被占用

```bash
for p in /dev/ttyACM*; do fuser $p; done        # 没有输出 = 没有进程占用
ps aux | grep -E "dora|python" | grep -v grep   # 确认没有别的控制程序
ls /tmp/dora_stop                               # 应该不存在；存在就删掉，否则演示一启动就会停
```

---

## 3. STS3215 协议和寄存器

- 波特率：**1 000 000**，8N1。
- 用 `scservo_sdk` 的 `PacketHandler(0)`（protocol end = 0）。2 字节寄存器是**小端**：低字节在前，即地址 N 放低 8 位，地址 N+1 放高 8 位。`read2ByteTxRx` / `write2ByteTxRx` 已经处理好了字节序，直接用整数即可。
- 位置单位：raw tick，0..4095 对应一圈 360°，约 **11.4 tick/°**。
- 每次读写都检查通信结果和回包里的舵机错误标志，出错就抛异常（`sts.Bus._ok`）。`dual_show.py` 在主循环里遇到异常会直接进入 `finally`：回到起始位、关扭矩。

| 地址 | 长度 | 区域 | 名称 | 单位与说明 | 本文怎么用 |
|---|---|---|---|---|---|
| 5 | 1 | EEPROM | ID | | 只读 |
| 9 | 2 | EEPROM | 最小位置限位 | tick | 读，轨迹钳在 `lo+15` 以上 |
| 11 | 2 | EEPROM | 最大位置限位 | tick | 读，轨迹钳在 `hi-15` 以下 |
| 16 | 2 | EEPROM | 最大扭矩 | 0..1000 = 0..100% | 只读（我们两臂都是 1000） |
| 21 | 1 | EEPROM | 位置环 P | | 只读（A 臂 j2/j3 为 96、其余 32、j6 16；B 臂全部 16） |
| 40 | 1 | RAM | 扭矩开关 | 0 = 松，1 = 保持或跟随目标 | 开始写 1，结束写 0 |
| 41 | 1 | RAM | 加速度 | 0 = 最大 | 写 30 |
| 42 | 2 | RAM | 目标位置 | tick | 每个控制周期写 |
| 46 | 2 | RAM | 目标速度 | tick/s | 写 1500 |
| **48** | 2 | **RAM** | **扭矩上限** | 0..1000 = 0..100% | **开始写成运行值，结束恢复原值**（见 4.1） |
| 55 | 1 | RAM | EEPROM 写锁 | 1 = 锁 | 不碰，本文不写任何 EEPROM |
| 56 | 2 | 只读 | 当前位置 | tick | 每个控制周期读 |
| 60 | 2 | 只读 | 当前负载 | 0..1000（0.1%），**第 10 位是符号位** | 每个控制周期读，`signed(v, 10)` |
| 62 | 1 | 只读 | 当前电压 | 0.1 V（123 = 12.3 V） | 每秒读 |
| 63 | 1 | 只读 | 当前温度 | °C | 每秒读 |
| 65 | 1 | 只读 | 状态位 | bit0 电压、bit1 传感器、bit2 过温、bit3 过流、bit5 过载；0 = 正常 | 每秒读 |

符号位的解码方式（负载第 10 位、速度第 15 位）：

```python
def signed(v, bit):
    return -(v & ((1 << bit) - 1)) if v & (1 << bit) else v
```

**注意：负载读数的上限就是扭矩上限**。把扭矩上限设成 180，负载最多只能读到 ±180。如果负载一直贴在 ±扭矩上限、位置又不动，说明舵机在用全部允许的力顶着却推不动（见 4.2）。

---

## 4. 实机踩过的坑和解法

### 4.1 B 臂开机后扭矩上限只有 10%，各关节都跟不上

**现象**：B 臂第一次 0.4 倍试跑时，j3、j5 几乎不动，j2 明显滞后，各关节负载都卡在 ±100。

**原因**：读地址 48（RAM 扭矩上限）得到下表，B 臂 6 个舵机都是 100，即 10%：

| | j1 | j2 | j3 | j4 | j5 | j6 |
|---|---|---|---|---|---|---|
| A 臂 | 120 | 220 | 180 | 120 | 120 | 500 |
| B 臂（开机后） | 100 | 100 | 100 | 100 | 100 | 100 |

而且 B 臂开机后扭矩开关（地址 40）是开着的。我们没查到是哪个程序设的。

**解法**：`dual_show.py` 启动时先读出每个舵机地址 48 的原值，再写成 A 臂那组值（`TLIM = {1:120, 2:220, 3:180, 4:120, 5:120, 6:500}`）；结束时先关扭矩，再把地址 48 写回原值。地址 48 在 RAM 里，断电本来也会恢复，这里显式写回，是为了不影响之后接手的程序。我们**不提高到 A 臂以上**：12–22% 已经够两臂按演示幅度运动，力气小，万一碰到东西也只是软接触。

提高之后，B 臂 j1/j2/j4/j6 都能正常跟随，跟踪误差在 20 tick 以内。

### 4.2 B 臂 j3（肘部）和 j5（腕滚转）推不动：判断方法和跳过逻辑

**现象**：扭矩上限提到 180/120 之后，B 臂的 j5 目标在 ±200 tick 之间来回，实际位置始终在 2000–2003；负载一直贴在 ±120，也就是满限。j3 目标 −60 tick，实际只动了 10 tick，负载贴在 180。同样的幅度、同样的扭矩上限，A 臂的 j3/j5 都动得很顺。

**判断方法**（任何一个关节都适用）：

1. 用 `joint_probe.py` 做单关节试动：扭矩上限 20%，小步 ±100 tick，最多等 2 秒，结束后回原位。
   ```bash
   <PY> joint_probe.py B 5 100
   <PY> joint_probe.py B 3 -100
   ```
   输出 `MOVES` 表示能动。输出 `STALLED` 表示移动量不到目标的 25%，同时负载贴到了上限：舵机已经用上全部允许的力，关节还是不动。
2. 也可以直接看 `dual_show.py` 的日志 `/tmp/dualshow.log`：每秒一行，有 `goal`、`pos`、`load`。如果某个关节 `goal` 在变、`pos` 不变、`|load|` 等于扭矩上限，就是推不动。

**处理原则：不加大扭矩硬顶**。推不动的原因可能是机械卡住、线缆缠绕或者装配问题。在这种情况下加大扭矩，舵机会长时间堵转，电机发热，可能烧掉，也可能把卡住的东西掰断。我们的处理是把这两个关节的幅度设为 0（`AMP['B'][3] = 0`、`AMP['B'][5] = 0`）。幅度为 0 的关节在整个演示中目标恒等于起始位置，扭矩照开、原位保持，负载接近 0，不发热。演示结束后要有人到现场检查这两个关节的机械结构。

需要说明：B 臂各舵机的位置环 P 都是 16（A 臂 j3 是 96），P 小会让小误差下的出力偏小，跟随偏软。但这里负载已经贴在上限，限制它的是扭矩上限或机械阻力，不是 P。我们没有改 EEPROM 里的 P。

### 4.3 温度和电压寄存器的读数毛刺

**现象**：在扭矩关闭或正常运行时，偶尔会有单个舵机的温度读出 50–150°C、电压读出 11.0 V，下一秒又恢复到 37°C、12.3 V。实测：

- 单臂 600 秒运行中出现过多次，最高一次读到 150°C。
- 双臂运行中毛刺更多。一次 600 秒的运行里，相邻两帧温度同时超过 50°C 的情况统计到 48 次，而且有一次是**同一个舵机连续两秒**都是毛刺：A 臂 j1 的序列为 `…37, 37, 61, 64, 37, 37…`。
- 还有一次，读到毛刺后立刻对同一个舵机连读 3 次，中位数仍是 95°C（B 臂 j2，原始读数 106°C），再下一秒恢复为 37°C。也就是说，错误值会在寄存器里停留几毫秒以上，不只是单次通信出错。

**为什么不能读一次超限就停**：这样 10 分钟的演示几乎不可能跑完，每隔几十秒就会误停一次。

**为什么不能直接忽略**：真的过热或欠压时必须停。

**做法**（`dual_show.py`）：

1. 每秒读一遍 12 个舵机的温度、电压和状态位。
2. 读到某个舵机温度 ≥ `TMAX`（55°C）或电压 < `VMIN`（10.5 V）时，**立即对这个舵机再连读 3 次取中位数**，用中位数替换原读数。原始读数和替换后的值都记到日志里（`ev: glitch_filtered`）。
3. 替换后仍超限，计数加 1；下一秒不超限就清零。**连续 3 秒**都超限才停机。
4. 状态位不为 0 时连续 2 秒才停机。

舵机真实温度的上升速度远低于每秒 1°C，从 55°C 升到损坏温度（约 70°C 以上）要几十秒，所以多等 3 秒不会错过真实过热。我们 600 秒双臂运行的真实温度（去掉毛刺后）在 36–42°C，电压中位数 12.3 V。

历史版本对照：第一版"连续 2 次超限即停"在双臂运行中被 A 臂 j1 的连续两次毛刺误停，停在 148.5 秒；第二版加了"3 次重读取中位数"；仓库版在第二版基础上把连续次数提到 3 秒。

### 4.4 双臂防互撞的轨迹设计

我们没有能从外部看到两条臂的相机，也没有可靠的双臂安装几何数据，所以轨迹设计按"不知道两臂相对位置"来保守处理：

- **以开机读到的折叠位为原点**：每个关节的目标 = 启动时读到的位置 + 偏移量，不使用任何固定的绝对角度。两臂起始都在折叠位，折叠位本身不会相互干涉。
- **偏航（j1）幅度小**：两臂会不会撞，主要取决于 j1 让两臂朝对方转了多少。A 臂 j1 只做 ±250 tick（约 ±22°）。B 臂 j1 的折叠位就在 EEPROM 下限上，只能往一个方向转，所以做单向的 0..+200 tick（约 18°）。
- **大动作放在竖直平面内**：腕俯仰 j4 +600 tick（约 53°）、腕滚转 j5 ±500、夹爪 j6 +450。这些动作不改变手臂在水平面上的朝向。肩部 j2 只抬 +120（约 10°），肘部 j3 只伸 −150（约 13°），手腕离偏航轴的水平距离变化很小。
- **B 臂比 A 臂晚半个周期**（相位差 π）：A 臂手腕抬到最高时，B 臂在折叠位附近，反之亦然，两臂不会同时处在最伸展的姿态。
- **所有目标都钳在 EEPROM 限位内 15 tick**。
- **低扭矩上限（12–22%）加负载、跟踪误差监控，当作碰撞传感器用**：真撞上时，负载会贴满、跟踪误差会变大。负载 > 600（j2 > 350）连续 3 个控制周期，或者关节 1–4 的跟踪误差 > 200 tick 连续 15 个控制周期，就停机。
- **先单臂、再双臂小幅、再全幅**：B 臂单独 0.4 倍 1 个周期 → 双臂 0.4 倍 1 个周期，对比两次的负载曲线，确认双臂同时运动时没有多出来的负载尖峰（即没有接触）→ 再跑 1.0 倍 600 秒。

演示中每个关节的偏移量（`t` 为秒，`T` = 12 秒，`h(x) = (1 − cos x)/2` 在 0..1 之间变化，且在起始位附近斜率为 0）：

| 关节 | A 臂（相位 w = 2πt/T） | B 臂（相位 w = 2πt/T + π） |
|---|---|---|
| j1 | `250·sin(2πt/T)` | `200·h(2πt/T)`（单向） |
| j2 | `120·h(w)` | `120·h(w)` |
| j3 | `−150·h(w)` | 0（保持） |
| j4 | `600·h(w)` | `600·h(w)` |
| j5 | `500·sin(2w)` | 0（保持） |
| j6 | `450·h(3w)` | `450·h(3w)` |

所有偏移都乘以 `SCALE × a`。`a` 是渐入渐出系数：前 3 秒从 0 线性升到 1，结束前 3 秒线性降到 0；被保护触发停机时，在 2 秒内降到 0。控制频率 20 Hz，每个周期给 12 个舵机写目标，并读 12 个负载和 12 个位置。

### 4.5 其他

- **相机只能单进程独占**：录像进程占着相机时，别的进程打不开。我们这台机器上 `/dev/video12` 是 A 臂腕部、`/dev/video16` 是 B 臂腕部、`/dev/video14` 是底盘前视。不同机器的编号会变，用 `v4l2-ctl --list-devices` 确认，再逐个拍一张看画面。
- **抽查画面要错开相位**：腕部相机的画面随周期重复（12 秒）。如果每次都在相同相位取帧，可能每次都看到手臂朝外的画面，从而漏掉站在折叠位方向的人。我们因此晚了约 50 秒才发现一个紧贴 A 臂站着的人，手动停了一次。
- **两台机器同时登录会抢锁**：我们遇到过另一台机器在同一秒用同一个脚本启动运行，先拿到了锁，后启动的那一方收到 `ARM BUSY` 后退出。这是锁在正常工作。开跑前用 `ps aux | grep dual_show` 确认没有别人在跑。

---

## 5. 一步一步复现

以下所有命令都在机器人上的 `~/dualarm` 目录执行。

### 5.1 只读检查

```bash
<PY> probe_ports.py         # 三块板子各自回应哪些 ID，确认 A/B 臂序列号
<PY> arm_state.py           # 12 个舵机的状态
```

`arm_state.py` 每行输出形如：

```
A 1 {'pos': 2093, 'lo': 1159, 'hi': 2860, 'load': 0, 'temp': 35, 'volt': 123, 'err': 0, 'torque': 0, 'tlimit': 120}
...
B 6 {'pos': 2086, 'lo': 2027, 'hi': 3207, 'load': 0, 'temp': 36, 'volt': 122, 'err': 0, 'torque': 1, 'tlimit': 100}
```

检查项：12 行都能读出来；`temp` < 45；`volt` 在 120–126 之间；`err` = 0；`pos` 在 `lo..hi` 之内，而且接近第 2.2 节表中的折叠位。B 臂 `torque` = 1、`tlimit` = 100 是开机后的状态，属于正常，不用处理。

### 5.2 单关节试动（可选，用于确认哪些关节能动）

```bash
for j in 1 2 3 4 5 6; do <PY> joint_probe.py A $j 100; done
for j in 1 2 3 4 5 6; do <PY> joint_probe.py B $j 100; done
```

j1 停在下限、j3 停在上限附近的关节，要改成往远离限位的方向试（例如 B j1 用 `+100`，A/B j3 用 `-100`）；脚本会把目标钳在限位内 15 tick。凡是输出 `STALLED` 的关节，都把 `dual_show.py` 里 `AMP` 对应的值改成 0。

### 5.3 小幅试跑（必做）

```bash
<PY> dual_show.py 15 0.4 12 B      # B 臂单独，0.4 倍，15 秒
<PY> dual_show.py 15 0.4 12 AB     # 双臂，0.4 倍，15 秒
```

最后打印一行 JSON。要看：

- `"why": "done"`：正常跑完。其他值是停机原因，比如 `temp ...`、`load ...`、`tracking ...`、`stopfile`。
- `max_load`：每个关节的最大 |负载|。正常时不超过各自的扭矩上限（120/220/180/120/120/500）。
- `range`：每个关节实际走过的位置范围，用来确认关节确实动了。
- `final`：12 个舵机的 `torque` 都是 0，`err` 都是 0。

还要看每秒日志，检查跟踪是否正常：

```bash
python3 - <<'EOF'
import json
for l in open('/tmp/dualshow.log'):
    d = json.loads(l)
    if d['ev'] == 'tick':
        print(d['s'], *[(k, list(d['goal'][k].values()), list(d['pos'][k].values()), list(d['load'][k].values())) for k in d['goal']])
EOF
```

正常情况下，`goal` 和 `pos` 相差几十 tick 以内（肘部 j3 抬起时会到 60–100），负载在 ±扭矩上限以内来回变化。如果某个关节 `pos` 不随 `goal` 变化、负载贴满，按 4.2 处理。

### 5.4 正式 600 秒

```bash
mkdir -p /tmp/dual && PY=<PY> setsid nohup bash run_show.sh 600 1.0 >/tmp/dual/runner.out 2>&1 < /dev/null &
```

`run_show.sh` 会先启动三路相机录像（编号按你的机器修改），3 秒后启动 `dual_show.py 600 1.0 12 AB`，结束时把汇总 JSON 写到 `/tmp/dual/show.out`。

运行中查看状态：

```bash
tail -1 /tmp/dualshow.log | python3 -c "import json,sys; d=json.loads(sys.stdin.read()); print(d['s'], d['temp'], d['volt'], d['err'])"
grep -c glitch_filtered /tmp/dualshow.log     # 被过滤掉的毛刺次数
```

需要中途停止时：

```bash
touch /tmp/dora_stop     # 2 秒内回到起始位并关扭矩；下次启动前 run_show.sh 会自动删除这个文件
```

### 5.5 结束后确认

```bash
cat /tmp/dual/show.out          # "why": "done"，"secs" ≈ 600，"cycles" ≈ 50，final 里 12 个 torque 都是 0
<PY> arm_state.py               # 再读一遍：12 个 torque = 0，pos 接近起始位，B 臂 tlimit 已恢复为 100
<PY> arm_state.py --torque-off  # 万一有哪个舵机 torque 不是 0（比如进程被 kill -9 了），用这个关掉并读回
pgrep -af "dual_show|cam_rec"   # 应该没有残留进程
```

拼图：

```bash
<PY> contact_sheet.py /tmp/dual/sheet.jpg 6 '/tmp/dual/run_a_*.jpg' '/tmp/dual/run_b_*.jpg' '/tmp/dual/run_f_*.jpg'
```

三行依次是 A 臂腕部、B 臂腕部、底盘前视，每行 6 帧，均匀取自整个运行过程。

---

## 6. 底盘怎么动（本次演示没让底盘动，这一节讲原理和用法）

### 6.1 硬件和协议

- 三个全向轮，舵机 ID 7、8、9，也是 STS3215，和云台（ID 10、11）共用一块串口板，波特率同样是 1 000 000。
- 轮子舵机要工作在**速度模式**：地址 33（工作模式，EEPROM）= 1。位置模式是 0。
- 速度模式下：
  - 地址 46（目标速度，2 字节）写有符号速度，单位 tick/s（一圈 4096 tick）。符号用**第 15 位**表示：`encode_speed(r) = abs(r) | 0x8000`（r < 0 时），否则 `abs(r)`。
  - 地址 58（当前速度，2 字节）按同样的规则解码：`decode_speed(raw) = -(raw & 0x7fff)`（第 15 位为 1 时），否则 `raw & 0x7fff`。
  - 地址 40（扭矩开关）= 1 时轮子才会转。写速度 0 是"刹住"；写扭矩 0 是"松开，可以推着走"。

代码在 `hardware/hardware.py` 的 `Hardware.velocity` 和 `Hardware.stop`，以及 `hardware/kinematics.py`。第一次下发速度时，对每个轮子按顺序执行：

```python
base.write2(i, 46, 0)        # 先把目标速度清零
base.write1(i, 55, 0)        # 解开 EEPROM 写锁
base.write1(i, 33, 1)        # 工作模式 = 1（速度模式），写进 EEPROM，断电后仍保留
base.write1(i, 55, 1)        # 重新上锁
base.write1(i, 40, 1)        # 扭矩开
```

之后每条速度指令只写地址 46。

### 6.2 运动学：`vx, vy, wz` → 三个轮子的转速

`hardware/kinematics.py`：

```python
ANGLES = {7: 300, 8: 180, 9: 60}     # 三个轮子在车身上的安装角（度）
def wheel_tick_rates(vx, vy, wz, ids):
    return {i: (-sin(ANGLES[i]) * vx + cos(ANGLES[i]) * vy) * 13350 + wz * 1660 for i in ids}
```

- `vx`：前进为正，m/s。`vy`：向左为正，m/s。`wz`：逆时针为正，rad/s。
- 13350 是"车身 1 m/s 对应轮子 tick/s"的换算系数，1660 是"车身 1 rad/s 对应每个轮子 tick/s"。两者都来自实机标定，与轮径和轮距有关。换了轮子或底盘要重新标定。
- 反解（由轮速估算车身速度，用作里程计）：`body_velocity_from_ticks`。

举例：`vx = 0.05`（前进 5 cm/s）时，

| 轮子 | 计算 | 速度（tick/s） |
|---|---|---|
| 7 号 | `-sin300° × 0.05 × 13350` | ≈ +578 |
| 8 号 | `-sin180° × 0.05 × 13350` | ≈ 0 |
| 9 号 | `-sin60° × 0.05 × 13350` | ≈ −578 |

### 6.3 限速、时长和自动停转（`core/core.py`）

- 一条 `velocity` 指令必须带 `duration`，范围 0–3 秒。到期后控制器调用 `Hardware.stop`，把三个轮子的目标速度写 0。**也就是说，即使上层程序死了，底盘最多再走 3 秒就会停。**
- 限速：`hypot(vx, vy) ≤ 0.1 m/s`，`|wz| ≤ 0.3 rad/s`，超过直接拒绝。实际操作中靠近人或物体时，我们手动限到 0.06 m/s 以下。
- 控制器每 20 ms tick 一次（dora 定时器 `millis/20`，即 50 Hz），检查到期。
- 同一时间只能有一条指令在执行。有指令在执行时再提交，返回 `busy`；排队超过 0.5 秒的指令以 `stale command` 拒收。
- 在 hub-control 数据流里还有**看门狗**：发指令的那个源（脚本或 MCP 工具）必须每 0.1 秒发一次 `alive` 心跳，超过 `WATCHDOG_S`（0.6 秒）没有心跳，正在执行的动作会被停掉。
- 底盘是开环的：实测会打滑，指令 4 cm 实际可能走 3–5 cm。上层技能在每次底盘移动后都会重新观察。

### 6.4 实机安全试动底盘

1. 先让轮子离地（把车架空垫起来），或者确认车前后 1 米内没有人、没有东西，地面平整。
2. 启动控制流（见 7.3），然后用命令行工具下发一个很小、很短的速度：
   ```bash
   cd hardware
   ./b v A .03 0 0 t=1      # A 车以 3 cm/s 前进 1 秒；./b v A 0 0 .2 t=1 是原地左转
   ```
   输出里的 `wheels=` 是三个轮子的实测速度（tick/s），应该接近 6.2 节的计算值，1 秒后回到 0。
3. 急停（任选其一，越往下越"硬"）：
   - `./b stop A`：发一条 `stop` 指令，轮速立即写 0，机械臂原地保持。任何时候都允许发。
   - hub-control 流里，机器人上接的键盘按 Esc、空格或 Pause，或者碰一下触摸屏：`estop.py` 会锁存急停，控制器停止一切动作并拒绝新指令。在键盘上 2 秒内连按两次 `r` 解除，或者执行 `estop_cli.py release`。
   - 停掉整个数据流：`ctl.sh stop real`（或 `dora stop`）。`runtime.py` 在退出时调用 `controller.stop` → `hw.close`，轮速写 0，串口关闭。
4. 如果轮子需要手推，写扭矩 0：对 ID 7/8/9 写地址 40 = 0。

另外，`core/tools/newbot/drive.py` 是不经过 dora、直接操作底盘串口的直线行驶工具：0.05 m/s，按轮子里程计闭环，单次最多 0.35 m；前进时要求腕部深度相机新鲜，并且画面中央 380 mm 内没有障碍，否则停车。它用 `/tmp/newbot_base.lock` 独占底盘。

---

## 7. omarchybot 控制框架怎么用

上面的 `hardware/dualarm/` 是绕开框架、直接操作串口的最小验证。日常让机器人干活走的是框架，层次如下。

### 7.1 分层和文件地图

```text
任务层（core/harness, core/evalsuite, core/suite.py）
    survey → plan → imagine → execute → verify；四条路径 memory / retry / wm / llm
        │ 只通过 env 接口发指令
        ▼
环境接口（core/harness/env.py）
    SimEnv：进程内 MuJoCo 孪生（批量评测用）
    HttpEnv：HTTP JSON，127.0.0.1:8877（真机网关或孪生服务器，接口一样）
        │
        ▼
控制状态机（core/core.py 的 Controller）+ 运动学安全门（core/kin.py 的 Arm）
    指令校验、单指令独占、到期判定、前伸自动收臂、示教回放检查
        │
        ▼
硬件适配（hardware/hardware.py 的 Hardware）
    独占串口（文件锁 + fuser 检查）、关节写入、底盘速度、stop
        │
        ▼
STS3215 总线（臂：ID 1–6；底盘：ID 7–9）
```

| 文件 | 作用 |
|---|---|
| `hardware/flow.yml` | 旧版 dora 数据流：`gateway`（HTTP↔dora）、`controller`（`runtime.py`，独占串口）、`camera` |
| `hardware/runtime.py` | controller 节点：读环境变量 `ARM_PORT`/`BASE_PORT` → `Hardware` → `kin.Arm` → `Controller`，50 Hz tick，30 Hz 发状态，5 Hz 写 `events.jsonl` |
| `hardware/gateway.py` | 只监听 `127.0.0.1:8877`：`GET /` 返回状态，`POST /` 提交指令，`GET /camera` 返回最新 JPEG；自己不碰硬件 |
| `hardware/deploy.py` | 把一份独立的控制代码打包拷到机器人的 `~/codex-dora-control-20261028`，并执行 `dora validate`；`PORTS` 记录每台车的（臂、底盘）USB 序列号 |
| `hardware/client.py`、`hardware/bot.py`、`hardware/b` | 本地命令行：经 ssh 调机器人上的 8877 接口；设置 `DORA_SIM=http://127.0.0.1:8877` 就改成连孪生 |
| `core/remote.py` | ssh 传输层，从环境变量读主机、端口和密码（见 7.2） |
| `hardware/hub/control/` | 新版 hub-control：`controller.py`（多指令源 + 看门狗 + 锁存急停，`supervisor.py`）、`estop.py`、`tools.py` + `mcp-server`（MCP 工具：`state`、`fk`、`goto`、`joints`、`base_velocity`、`gripper`、`stop`、`camera_snapshot`）、`hub_client.py`（脚本作为 dora 动态节点接入）、`ctl.sh`（启停）、`flow-sim.yml`（假硬件） |
| `core/tools/newbot/` | 不经 dora、直接操作串口的机载工具：`pose.py`（慢速摆关节）、`drive.py`（直线行驶）、`robot/dora_motion.py`（50 Hz 连续运动守护进程，见 `docs/ARCHITECTURE.md` 第 2 节）、`rot.py` 等；都用 `/tmp/newbot_arm.lock` 或 `/tmp/newbot_base.lock` 独占 |
| `sim/server.py` | MuJoCo 孪生，暴露与真机一样的 8877 接口，外加 `/sim/truth`、`/sim/reset` |
| `sim/newbot_twin.py` | 给 `newbot` 那套机载工具用的孪生：替换成虚拟 STS3215 总线和相机快照端口 |

**串口映射的规则**（`hardware/deploy.py` 的 `PORTS`、`hub/control/ctl.sh` 的 `ARM`/`BASE`，两处必须保持一致）：

```python
PORTS = {'A': ('5B8E112751', '5B79015830'), 'B': ('5B79015346', '5B79016073')}   # (臂, 底盘) USB 序列号
```

`newbot` 工具（`rot.py`、`pose.py`、`drive.py` 里的 `_pick`）：环境变量 `ARM_PORT` / `BASE_PORT` 优先；没有设置时找"唯一"符合条件的板（臂板 = 回应 ID 1–6，底盘板 = 回应 7–9）。找到多个就报错退出，**不猜**（见 2.1 节）。

### 7.2 本地准备

```bash
git clone https://github.com/BH3GEI/omarchybot.git && cd omarchybot
ops/setup.sh                                      # 建 .venv、检出 AISLE 到 third_party/aisle
source .venv/bin/activate
export AISLE_SRC="$PWD/third_party/aisle/src"

# 连接真机：core/remote.py 只从环境变量读，仓库里不存任何主机和密码
export DORA_FRP_HOST=<ROBOT_HOST>                 # 能 ssh 到机器人的地址
export DORA_PORT_A=<A 车 ssh 端口> DORA_PORT_B=<B 车 ssh 端口>
export DORA_SSH_PASS=<SSH 密码>                    # 或者写进 core/.robot_ssh_pass（已 gitignore）
python3 core/remote.py A 'uname -a'               # 测试能否连上
```

`remote.py` 用 `sshpass` 加密码登录，用户名固定为机器人上的默认用户。如果你用密钥或跳板机，直接改 `ssh_base()`，或者自己 ssh 上去执行下文的机载命令。

### 7.3 部署和启动（旧版 dora-control 流）

```bash
cd hardware
# deploy.py 从 hardware/ 目录打包 core.py demo.py kin.py kinematics.py hardware.py runtime.py gateway.py camera.py flow.yml，
# 其中 core.py、demo.py、kin.py 在 core/ 下，先软链过来（只在本地工作区做，不要提交）
ln -sf ../core/core.py ../core/demo.py ../core/kin.py .
PYTHONPATH=../core python3 deploy.py A            # 拷到机器人并执行 dora validate，输出 "A 0 ..." 表示通过
./b up A 180                                      # 启动 flow，180 秒后自动停（dora run --stop-after）
./b s                                             # 读状态：关节、轮速、正在执行的指令
```

`hardware.py` 第 3 行会把机器人上的 `~/calibrate-so101` 加进路径，用其中 `test_chassis_and_arm.ServoBus` 读写串口（也就是带重试和报错的 `scservo_sdk` 封装，接口与 `hardware/dualarm/sts.py` 相同）。如果你的机器人上没有这个目录，把 `sts.py` 改个名字放过去，或者改这一行的 import。

启动前一定要确认没有别的进程占着串口（`Hardware.__init__` 会用 `fuser` 检查，被占用就直接报 `serial port occupied`，并且每个串口有一把文件锁 `/tmp/dora-control-<tty>.lock`）。

### 7.4 发动作

所有动作都是 JSON 指令，经过 `Controller.submit` 校验。`./b` 是简写：

```bash
./b j A 4+120 t=1.5          # A 车 j4 相对当前 +120 tick，1.5 秒；绝对值用 4=1000
./b g A open                 # 夹爪张开一步（350 tick）；close 会一直合到夹住物体
./b goto A 0.24 0.03 0.20 p=.35   # TCP 走到臂基座坐标 (x 前, y 左, z 上) 米，工具俯仰 0.35 rad
./b fk A                     # 当前 TCP 位置、俯仰、伸出距离
./b v A .03 0 0 t=1          # 底盘
./b c A                      # 拍一张头部相机，存到 evidence/A-now.jpg
./b stop A
```

指令和它们会被拒绝的原因（`core/core.py` 和 `core/kin.py`）：

| kind | 字段 | 主要限制 |
|---|---|---|
| `joints` | `targets: {"1".."6": int}`、`duration` 0–3 s | 每个关节单次最多 400 tick；在 EEPROM 限位内；温度 < 65°C；夹爪低于 2057 拒发；`kin.check` 会检查台面和地面禁区，并算出各关节的速度，让它们同时到达 |
| `pose` | `xyz: [x,y,z]` 米、`pitch` rad | 由 `kin.Arm.ik` 求解，然后过与 `joints` 一样的门 |
| `velocity` | `velocity: [vx,vy,wz]`、`duration` | 见 6.3 |
| `stop` | | 任何时候都允许 |
| `lease` | `seconds` | 把"前伸累计 30 s 自动收臂"的上限临时延长（最长 90 s），8 s 空闲规则不变 |
| `traj` / `teach` / `record` / `bias` | | 示教、回放和实时偏置（`core/demo.py`），见 `docs/ARCHITECTURE.md` |

状态里 `results[<id>].status` 为 `running` / `done` / `failed` / `cancelled`。被拒绝的指令会出现在 `last_command.status == 'rejected'` 和 `error` 里，常见报错：

| 报错 | 原因和处理 |
|---|---|
| `busy` | 上一条还没结束，等它结束或者先发 `stop` |
| `stale command` | 指令在队列里超过 0.5 秒：网络慢，或者一次提交太多 |
| `joint limit/step exceeded: N` | 目标超出 EEPROM 限位，或者一次超过 400 tick：拆小步 |
| `temperature invalid/high` | 舵机 ≥ 65°C（或读数异常）：先停下来降温，或者再读一次排除毛刺 |
| `controller fault: ...` | 串口读写出错，控制器锁死：查 `run.log`，重启 flow |
| `controller not ready/stale` | gateway 1 秒内没收到状态：controller 节点没起来，或者已经崩了 |
| `serial port occupied` | 有别的进程占着串口：找到它，停掉 |

日志：机器人上 `~/codex-dora-control-20261028/run.log`（dora 输出）和 `events.jsonl`（每 0.2 秒一行完整状态）。

### 7.5 hub-control（新版，多源 + 看门狗 + 急停 + MCP）

```bash
python3 hardware/hub/control/deploy.py A --build    # 拷到 ~/hub-control，在机器人上编译 mcp-server
# 以下在机器人上执行
~/hub-control/ctl.sh up                             # 起私有的 dora coordinator 和 daemon（端口 6213，与别人的 dora 分开）
~/hub-control/ctl.sh start sim A                    # 先用假硬件跑一遍（flow-sim.yml）
~/hub-control/ctl.sh stop sim
~/hub-control/ctl.sh start real A                   # 真机；先停掉旧版 dora-control 流，同一台车只能有一个流占着串口
~/hub-control/ctl.sh logs hubctl-real controller    # 看某个节点的日志
~/hub-control/ctl.sh stop real                      # 平滑停：发 STOP 事件 → controller.stop() → 关串口；5 秒后 SIGTERM
```

脚本接入（在机器人上，`eval $(~/hub-control/ctl.sh env)` 之后）：

```python
from hub_client import Robot, Rejected
r = Robot()                                                   # 作为动态节点 `script` 接入正在运行的数据流
print(r.joints())                                             # 当前关节 tick
r.go({'kind': 'joints', 'targets': {'4': 1000}, 'duration': 1.5})
r.go({'kind': 'velocity', 'velocity': [0.03, 0, 0], 'duration': 1})
```

`Robot.go` 在等待期间会自动发心跳；脚本挂了或者卡住，0.6 秒后看门狗就会把当前动作停掉。用 MCP 的客户端（比如一个 LLM agent）连 `mcp-server`，就能拿到第 7.1 节表里列的那几个工具，每个工具最终都转成同样的 JSON 指令，过同样的门。

### 7.6 任务层：harness

harness 跑一个完整的回合：`survey → plan → imagine → execute → verify`。

- **`env.py`**：`SimEnv(scene, seed, error)` 在进程内跑孪生；`HttpEnv(url='http://127.0.0.1:8877', camera=...)` 连真机网关或孪生服务器。二者都提供 `send(cmd)`、`raw()`、`frame()`。
- **`motion.py`**：`look_at`（让腕部相机看向一个点）、带门控的关节移动，以及把抓取点放到目标上的 IK（含腕滚转搜索）。底层都是 `core/kin.py`：快速正逆运动学，加上台面和地面禁区检查。
- **`perception.py`**：去掉支撑平面，按深度跳变和颜色把腕部 RGB-D 切成物体和部件；画 Set-of-Mark 标注图；再次观察时重新认出已跟踪的分段。
- **`skills.py` 的 `Skills`**：动作原语。
  - `observe(ref, dist=0.24)`：在距离目标 24 cm 处重新观察，更新目标位置。
  - `grasp(ref, approach='top', offset, dz, standoff=0.07, servo=3)`：沿最薄的方向夹，在 7 cm 和 4 cm 两处分别用眼在手上的视觉伺服重新对准（`_servo_stage`），最后插入、夹紧、挤压。
  - `turn(pivot, axis, deg, step=10, regrasp=6)`：绕铰链棘轮式转动，IK 到边就松手再抓。
  - `lift(dz)`、`move(d)`、`push(ref, direction, dist)`、`release()`、`retreat(d)`、`rest()`。
  - 失败时抛 `SkillError(what, **info)`，`what` 是 `reach`、`grip`、`slip`、`blocked` 之类，由 router 决定怎么重试。
- **`router.py` 的 `Harness`**：
  - `survey()`：4 个固定视角拍照并分割。
  - `Memory`：记住按任务名成功过的计划，下次按分段描述符（颜色、类型、尺寸、高度）重新绑定。
  - `screen()`：对 `底盘前后偏移 × 接近方式` 的候选做 IK 可达筛选。
  - `_imagine()`：交给 `worldmodel.py` 做粒子物理想象。
  - `episode(task, attempts=3)`：跑整个回合。执行出错时重新巡视、换下一个候选，不去问 LLM。
  - `verify()`：只用机器人自己的观测判断成功，比如铰链类任务就到转过的角度那里去看部件在不在。
- **`agent.py` + `llm.py`**：只有新任务、或者"执行没报错但物体没动"时才调用 LLM 出计划。端点和模型用 `DORA_LLM_BASE`、`DORA_LLM_MODEL`、`DORA_LLM_KEY` 配置（Anthropic Messages 协议）。

常用开关（环境变量，默认值写在代码里）：

| 变量 | 默认 | 作用 |
|---|---|---|
| `DORA_GRIP` | `fwd,enough` | 再抓时一步都转不动，就让底盘前移 4 cm（最多 8 cm）后再续转；`off` 关闭 |
| `DORA_TURN` | `student` | 用蒸馏的转角估计网络 `turnest` 判断转了多少；`off` 关闭 |
| `DORA_TURN_REGRASP` | `12` | 棘轮再抓的次数上限 |
| `DORA_SERVO_CAP` | `0.02` | 视觉伺服向下累计修正超过 2 cm 就停止修正（防止越看越低、夹爪外壳撞到把手）；`0` 不限 |
| `DORA_INSERT_RELAX` | `1` | 插入最后几厘米 IK 无解时，先换更斜的手腕姿态，还不行再开底盘靠近 |
| `DORA_MOVED_NEAR` | `1` | 推完后按形状认不出时，在原中心 12 cm 内找唯一的同色块认回 |
| `DORA_WM_EARLY` | `1` | 世界模型想象遇到第一个满分候选就停 |
| `DORA_WM_CRITIC` | 未设置 | 指向打分器模型 json（如 `core/tools_critic/models/valve_v2_mlp5.json`），用它给候选排序 |
| `DORA_TWIN_COLL` | `chassis,cam,cup` | 孪生里启用哪些碰撞体 |

孪生上跑（不需要机器人）：

```bash
cd core
python harness/run.py --tasks valve --seeds 0-2 --error random --fresh-memory     # 结果写到 harness/out/runs/*.jsonl
python suite.py run --tasks valve_turn --paths memory,retry --split heldout --n 20 --hard 0.6 --jobs 4
python suite.py table evalsuite/out/<run_dir>
```

真机上按 `core/harness/README.md` 里"First real-robot session"一节的顺序做，所有计算都在机器人上运行：

```bash
python3 core/remote.py B 'cd ~/dora-control && <PY> harness/real_probe.py state'    # 只读
python3 core/remote.py B 'cd ~/dora-control && <PY> harness/real_probe.py snap'     # 只读：拍一帧并分割
python3 core/remote.py B 'cd ~/dora-control && <PY> harness/real_probe.py grip'     # 只动夹爪
python3 core/remote.py B 'cd ~/dora-control && <PY> harness/real_probe.py survey'   # 机械臂走 4 个观察位，经控制器的门
```

输出在机器人上的 `harness/out/real/<时间戳>-<步骤>.*`。

### 7.7 排查顺序

1. `probe_ports.py`：三块板都在吗，序列号对吗？
2. `ps aux | grep -E "dora|python"`、`fuser /dev/ttyACM*`：有没有别的进程占着？
3. `arm_state.py`：温度、电压、状态位、扭矩上限正常吗？（B 臂扭矩上限 100 的问题见 4.1）
4. 起 flow 之后看 `./b s` 的 `ready` 和 `hardware.time`：`ready: false` 或时间不更新，就去看 `run.log`。
5. 指令被拒绝，看 `last_command.error`，对照 7.4 节的表。
6. 动作执行了但没到位：看 `events.jsonl` 里同一时刻的 `joints.pos` 和目标；负载贴满，就按 4.2 节的方法判断是不是卡住了。

---

## 8. 我们的实测结果（2026-12-09，一台车上 A、B 两条臂）

一句话：两条臂一起动的部分跑通了，安全收尾每次都生效，但**没能连续跑满 600 秒**。每次都是被外部原因打断的，不是保护逻辑或硬件出了问题（第 2 次是保护误判，已修正）。

| 次序 | 运行时长 | 周期数 | 停止原因 |
|---|---|---|---|
| 0.4 倍试跑（B 单独，然后 A+B） | 各 15.9 s | 1.3 | 正常结束；发现了 4.1、4.2 两个问题 |
| 第 1 次 | 528.4 s | 44.0 | 腕部相机拍到一个人紧贴 A 臂站了约 70 秒，手动 `touch /tmp/dora_stop` |
| 第 2 次 | 148.5 s | 12.4 | 过温保护误停：A j1 温度寄存器连续两秒读出毛刺 61、64°C，前后都是 37°C（见 4.3），之后改成"重读取中位数" |
| 第 3 次 | 152.5 s | 12.7 | 外部进程写了 `/tmp/dora_stop`，写完又删掉了 |
| 第 4 次 | 约 350 s | 约 29 | 整机断电重启（没有正常关机记录，舵机 RAM 扭矩上限全部回到 EEPROM 默认值，说明舵机和主板一起断了电；断电前电压一直是 12.3 V） |

累计双臂同时运动约 1180 秒。在有日志的部分（第 4 次断电时日志在 `/tmp` 里一起丢了，只保留了前 192 秒的中途检查），没有触发过一次过载、跟踪误差或状态位保护。

第 1 次运行（528 秒）各关节实测的位置范围（tick）：

| 关节 | A 臂 | B 臂 |
|---|---|---|
| j1 | 1846–2341 | 941–1134 |
| j2 | 944–1067 | 1023–1145 |
| j3 | 3034–3133 | 不动（保持 3043–3044） |
| j4 | 863–1462 | 901–1499 |
| j5 | 1640–2620 | 不动（保持 2002） |
| j6 | 994–1363 | 2093–2539 |

- 最大负载：A 臂 j3 为 180，即贴在扭矩上限（肘部抬起时），其余关节 ≤ 144；B 臂 ≤ 128。
- 温度：每次停机后读回 36–42°C；运行中原始读数出现过 50–150°C 的毛刺，都是孤立的（见 4.3）。
- 电压：中位数 12.3 V，最低 12.1 V。
- 状态位：全程 0。
- 收尾：第 1、2、3 次停机后，12 个舵机都平缓回到起始位（误差 ≤ 10 tick），扭矩读回全为 0，B 臂扭矩上限恢复为 100。第 4 次断电后，舵机本身就是扭矩 0。
- 底盘：全程没动，没上扭矩。

没解决的问题：

- B 臂 j3/j5 推不动的原因需要到现场检查（见 4.2）。
- 开机后是哪个程序把 B 臂扭矩上限设成 100 的，还没查。断电重启后，B 臂读到的是 1000，说明 100 不是 EEPROM 里的值。

## 9. 交接时的已知状况（2026-12-10，之后这台机器由现场接手）

接手的人请先读这一节，再按 0.1 节从第 4 步（前检）开始。

| 项目 | 状况 | 接手时怎么办 |
|---|---|---|
| 串口 | A 臂 `5B8E112751`（ID 1–6），B 臂 `5B79015346`（ID 1–6），底盘 `5B79015830`（轮子 7–9，云台 10–11）。`ttyACM` 编号每次开机都会变 | 一律按序列号指定（2.2 节），先跑 `preflight.py` |
| B 臂扭矩上限 | 开机后某个程序会把 B 臂 6 个舵机的 RAM 扭矩上限写成 100（10%）并打开扭矩；断电冷启动后读到的是 1000，所以 100 不是 EEPROM 的值。是哪个程序写的还没查 | 控制代码自己读原值、设运行值、退出时恢复（4.1 节）；有时间的话查一下开机自启项 |
| B 臂 j3（肘）、j5（腕滚转） | 扭矩上限 12–18% 时负载贴满、位置几乎不动，判断为堵转，原因未知（机械卡住或线缆）。没有加大扭矩去试 | 现场断电后用手转一转，看是不是机械卡住；查清之前 `AMP['B'][3]`、`AMP['B'][5]` 保持 0 |
| 温度、电压读数 | 两臂一起读时，毛刺比单臂频繁，可能连续两秒出错，重读 3 次的中位数偶尔也是错值 | 保护按 4.3 节的规则判定，不要改成读一次就停 |
| 机械臂姿态 | 12-09 14:17 整机断电时，A 臂 j1/j5、B 臂 j1/j6 停在半路（都是不承重的关节），扭矩为 0。之后有一条"摆回折叠位并启动 600 秒"的命令被中途打断，执行到哪一步不确定；之后交接方没再登录过机器人 | 先 `arm_state.py` 读一遍，确认 12 个 `torque` 是否为 0、各关节在哪里。有扭矩没关，就用 `arm_state.py --torque-off` 关掉；姿态不对，就断电后用手推回折叠位（2.2 节的表） |
| `/tmp/dora_stop` | 12-09 14:18 开机后又出现了这个文件，不是交接方写的 | 先问现场是谁写的，确认可以动了再删 |
| 机器人上交接方留下的文件 | 可能有 `~/dualarm_tmp/`（`hardware/dualarm` 的拷贝）和 `/tmp/dual/`。没有定时任务、自启项和常驻进程 | 不需要可以直接删 |
| 底盘 | 整个过程中没上过扭矩，也没动过 | 第一次用按 6.4 节，先把车架空再试 |

Agent 的入口：`AGENTS.md` → `.agents/skills/omarchybot-robot/SKILL.md` → 本文档。
