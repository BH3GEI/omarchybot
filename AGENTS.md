# 给 Agent 的说明

**要在实体机上做任何事（动臂、动底盘、读舵机、部署或启动控制框架），先读 `.agents/skills/omarchybot-robot/SKILL.md`，再照 `docs/dual-arm-demo.md` 的 0.1 节一步步做。脚本在 `hardware/dualarm/`，第一步永远是运行只读的 `preflight.py`。**

这个仓库有两部分：MuJoCo 数字孪生（不碰硬件），以及实体机驱动栈（Orange Pi + 两条 SO-101 机械臂 + 三轮全向底盘，舵机是 STS3215）。

## 先看哪里

| 要做的事 | 先读 |
|---|---|
| 在实体机上做任何操作（动臂、动底盘、读舵机、部署 dora 或 hub-control、跑真机任务） | **先加载 Skill `.agents/skills/omarchybot-robot/SKILL.md`**（`.claude/skills/omarchybot-robot` 是同一份），然后照 `docs/dual-arm-demo.md` 的 0.1 节一步步做 |
| 只在孪生上跑评测 | `README.md` 的"复现指南"一节，以及 `core/harness/README.md` |
| 架构和安全机制 | `docs/ARCHITECTURE.md` |
| 标定和硬件笔记 | `docs/HARDWARE_NOTES.md` |

## 实体机的硬规则（详见 Skill）

1. 动之前先在机器人上运行 `hardware/dualarm/preflight.py`，只有 `ALL PASS` 才能继续。
2. 串口按 USB 序列号指定，不猜，不用 `ttyACM*`。
3. 同一台车同一时间只能有一个控制进程。
4. `/tmp/dora_stop` 存在，或者有陌生的进程或登录，就先停下来问。
5. 结束时两臂回到折叠位，12 个舵机扭矩读回全为 0。

## 仓库规则

- 不提交主机地址、端口、密码、跳板机名、个人本地路径。连接信息走环境变量（`DORA_FRP_HOST`、`DORA_PORT_A`、`DORA_SSH_PASS`），或者在文档里用 `<ROBOT_HOST>` 这类占位符。`core/.robot_ssh_pass` 已在 `.gitignore` 里。
- 评测命令在 `core/` 目录下执行，先 `source .venv/bin/activate` 并设置 `AISLE_SRC`。
