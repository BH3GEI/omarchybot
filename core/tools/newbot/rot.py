import os
import sys;sys.path.insert(0,'/home/HwHiAiUser/calibrate-so101')
#!/usr/bin/env python3
"""底盘舵机 + SO101 机械臂硬件冒烟测试.

默认只扫描和读取,不会让舵机运动。确认 ID 映射正确后,再显式加 --move
做当前位置附近的小幅往返测试、--rotate 让底盘原地旋转(--rotate-turns 圈)、
或 --drive 让底盘直线运动(前进/右平移 N 秒)。
"""



import argparse
import glob
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from motors import Motor, MotorCalibration, MotorNormMode  # noqa: E402
from motors.feetech import FeetechMotorsBus, OperatingMode, TorqueMode  # noqa: E402


ADDR_MODEL = 3
ADDR_MIN_LIMIT = 9
ADDR_MAX_LIMIT = 11
ADDR_HOMING = 31
ADDR_TORQUE = 40
ADDR_ACC = 41
ADDR_GOAL_POS = 42
ADDR_PRESENT_POS = 56
ADDR_PRESENT_VOLTAGE = 62
ADDR_PRESENT_TEMP = 63
ADDR_MOVING = 66

# 恒速(轮)模式驱动寄存器,与导航栈 Rust 底盘节点 sdk_node/src/main.rs 一致:
# 启动序列 = 速度清零 -> 解锁(55) -> 模式(33)=1 -> 上锁 -> 扭矩(40)=1,
# 速度走 GOAL_SPEED(46),符号幅值编码(bit15=方向),读回 PRESENT_SPEED(58)同编码。
ADDR_MODE = 33
ADDR_SPEED = 46
ADDR_PRESENT_SPEED = 58
ADDR_LOCK = 55

VELOCITY_MODE = 1
ANGULAR_TICKS_PER_RADPS = 1660.0  # 导航栈标定: 纯旋转时每 rad/s 对应每轮 tick 数
LINEAR_TICKS_PER_MPS = 13350.0  # 导航栈标定: 轮线速度 m/s -> tick/s
MAX_ROTATE_TICK_RATE = 1500
# 轮 ID -> 安装角(deg),与导航 yml WHEEL_IDS 9,8,7 / WHEEL_ANGLES_DEG 60,180,300 对应
WHEEL_ANGLE_DEG_BY_ID = {7: 300.0, 8: 180.0, 9: 60.0}

MAX_POS = 4095
FACTORY_LIMITS = (0, MAX_POS)

ARM_IDS = set(range(1, 7))
CHASSIS_IDS = {7, 8, 9}
GIMBAL_IDS = {10, 11}
KNOWN_IDS = ARM_IDS | CHASSIS_IDS | GIMBAL_IDS
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
ARM_MOTORS = {
    "shoulder_pan": Motor(1, "sts3215", MotorNormMode.DEGREES),
    "shoulder_lift": Motor(2, "sts3215", MotorNormMode.DEGREES),
    "elbow_flex": Motor(3, "sts3215", MotorNormMode.DEGREES),
    "wrist_flex": Motor(4, "sts3215", MotorNormMode.DEGREES),
    "wrist_roll": Motor(5, "sts3215", MotorNormMode.DEGREES),
    "gripper": Motor(6, "sts3215", MotorNormMode.RANGE_0_100),
}

ROLE_LABELS = {
    "arm": "机械臂",
    "chassis": "底盘舵机",
    "gimbal": "环境相机云台",
    "unknown": "未知设备",
}

EXPECTED_IDS = {
    "arm": [1, 2, 3, 4, 5, 6],
    "chassis": [7, 8, 9],
    "gimbal": [10, 11],
}

MODEL_NAMES = {
    777: "STS3215",
    2825: "STS3250",
    11272: "SM8512BL",
    1284: "SCS0009",
}


@dataclass(frozen=True)
class PortScan:
    port: str
    servos: dict[int, dict[str, int | tuple[int, int]]]
    error: str | None = None


def decode_sign_magnitude(value: int, bits: int = 11) -> int:
    magnitude = value & ((1 << (bits - 1)) - 1)
    return -magnitude if value & (1 << (bits - 1)) else magnitude


def encode_speed(rate: float) -> int:
    """把轮速(tick/s)编码为 GOAL_SPEED 寄存器值: bit15=方向,低 15 位=幅值。"""
    magnitude = min(abs(int(rate)), 0x7FFF)
    return magnitude | 0x8000 if rate < 0 else magnitude


def decode_speed(raw: int) -> int:
    """解码 PRESENT_SPEED 寄存器值(符号幅值,bit15=方向)。"""
    magnitude = raw & 0x7FFF
    return -magnitude if raw & 0x8000 else magnitude


def rotation_duration_s(turns: float, tick_rate: int) -> float:
    """原地旋转 turns 周所需时间(按导航栈标定 tick->rad/s 换算)。"""
    if tick_rate <= 0:
        raise ValueError("tick_rate 必须 > 0")
    return turns * 2.0 * math.pi * ANGULAR_TICKS_PER_RADPS / tick_rate


def wheel_tick_rates(vx: float, vy: float, wz: float, ids: list[int]) -> dict[int, float]:
    """Kiwi 正运动学: 车身速度 (vx=前, vy=左, wz=逆时针) -> 各轮 tick/s。

    与 Rust 底盘节点 KiwiKinematics::wheel_speeds 一致:
    tick = (-sin(a)*vx + cos(a)*vy) * LINEAR_TICKS_PER_MPS + wz * ANGULAR_TICKS_PER_RADPS
    """
    return {
        sid: (
            -math.sin(math.radians(WHEEL_ANGLE_DEG_BY_ID[sid])) * vx
            + math.cos(math.radians(WHEEL_ANGLE_DEG_BY_ID[sid])) * vy
        )
        * LINEAR_TICKS_PER_MPS
        + wz * ANGULAR_TICKS_PER_RADPS
        for sid in ids
    }


def body_velocity_from_ticks(ticks: dict[int, float]) -> tuple[float, float, float]:
    """Kiwi 逆运动学: 各轮 tick/s -> 车身 (vx, vy, wz),与 Rust chassis_velocity 一致(3x3 精确解)。"""
    ids = sorted(ticks)
    rows = []
    for sid in ids:
        a = math.radians(WHEEL_ANGLE_DEG_BY_ID[sid])
        rows.append(
            [
                -math.sin(a) * LINEAR_TICKS_PER_MPS,
                math.cos(a) * LINEAR_TICKS_PER_MPS,
                ANGULAR_TICKS_PER_RADPS,
            ]
        )
    (a, b, c), (d, e, f), (g, h, i) = rows
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-12:
        raise ValueError("Kiwi 运动学矩阵奇异")
    t0, t1, t2 = (ticks[sid] for sid in ids)
    inv = [
        [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
        [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
        [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det],
    ]
    vx = inv[0][0] * t0 + inv[0][1] * t1 + inv[0][2] * t2
    vy = inv[1][0] * t0 + inv[1][1] * t1 + inv[1][2] * t2
    wz = inv[2][0] * t0 + inv[2][1] * t1 + inv[2][2] * t2
    return vx, vy, wz


def segment_label(vx: float, vy: float) -> str:
    """直线运动段的人读标签。"""
    if abs(vx) >= abs(vy):
        return "前进" if vx >= 0 else "后退"
    return "左平移" if vy >= 0 else "右平移"


def role_for_id(servo_id: int) -> str:
    if servo_id in ARM_IDS:
        return "arm"
    if servo_id in CHASSIS_IDS:
        return "chassis"
    if servo_id in GIMBAL_IDS:
        return "gimbal"
    return "unknown"


def expected_ids_for_role(role: str) -> list[int]:
    return list(EXPECTED_IDS.get(role, []))


def safe_target(position: int, delta: int, min_limit: int, max_limit: int) -> int:
    low = max(0, min_limit)
    high = min(MAX_POS, max_limit)
    if high < low:
        low, high = 0, MAX_POS
    return max(low, min(high, position + delta))


def motion_plan(position: int, amplitude: int, min_limit: int, max_limit: int) -> list[int]:
    return [
        safe_target(position, amplitude, min_limit, max_limit),
        safe_target(position, -amplitude, min_limit, max_limit),
        safe_target(position, 0, min_limit, max_limit),
    ]


def calibrated_zero_raw_targets(
    calibration: dict[str, MotorCalibration],
    include_gripper: bool = False,
) -> dict[str, int]:
    names = list(ARM_JOINTS)
    if include_gripper:
        names.append("gripper")
    return {
        name: int((calibration[name].range_min + calibration[name].range_max) / 2)
        for name in names
        if name in calibration
    }


def interpolated_joint_steps(
    current: dict[str, float],
    target: dict[str, float],
    step_deg: float,
) -> list[dict[str, float]]:
    if step_deg <= 0:
        raise ValueError("step_deg must be > 0")
    max_delta = max((abs(target[name] - current[name]) for name in target), default=0.0)
    count = max(1, int(max_delta / step_deg + 0.999))
    steps = []
    for idx in range(1, count + 1):
        ratio = idx / count
        steps.append({
            name: current[name] + (target[name] - current[name]) * ratio
            for name in target
        })
    return steps


def ids_for_roles(servos: dict[int, dict[str, int]], roles: set[str]) -> list[int]:
    return [servo_id for servo_id in sorted(servos) if role_for_id(servo_id) in roles]


def lsusb_mentions_orbbec(output: str) -> bool:
    text = output.lower()
    return any(marker in text for marker in ("orbbec", "obsensor", "gemini", "2bc5:"))


def run_lsusb() -> str:
    try:
        result = subprocess.run(
            ["lsusb"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=3,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return ""
    return result.stdout or ""


def import_scs():
    try:
        import scservo_sdk as scs
    except ImportError as exc:
        raise SystemExit(
            "缺少 scservo_sdk。请在 20T 的 gosim 环境运行,例如:\n"
            "  /home/HwHiAiUser/.conda/envs/gosim/bin/python test_chassis_and_arm.py\n"
        ) from exc
    return scs


class ServoBus:
    def __init__(self, port: str, baudrate: int = 1_000_000):
        self.port = port
        self.baudrate = baudrate
        self.scs = import_scs()
        self.port_handler = self.scs.PortHandler(port)
        self.packet_handler = self.scs.PacketHandler(self.scs.SCS_END)

    def __enter__(self) -> "ServoBus":
        if not self.port_handler.openPort():
            raise RuntimeError(f"打开串口失败: {self.port}")
        if not self.port_handler.setBaudRate(self.baudrate):
            raise RuntimeError(f"设置波特率失败: {self.port} @ {self.baudrate}")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.port_handler.closePort()

    def _check(self, result: int, error: int, context: str) -> None:
        if result != self.scs.COMM_SUCCESS:
            msg = self.packet_handler.getTxRxResult(result)
            raise RuntimeError(f"{context}: 通信失败 {msg}")
        if error:
            msg = self.packet_handler.getRxPacketError(error)
            raise RuntimeError(f"{context}: 舵机错误 {msg}")

    def ping(self, servo_id: int) -> int | None:
        model, result, _error = self.packet_handler.ping(self.port_handler, servo_id)
        if result != self.scs.COMM_SUCCESS:
            return None
        return model

    def read1(self, servo_id: int, address: int) -> int:
        value, result, error = self.packet_handler.read1ByteTxRx(
            self.port_handler, servo_id, address
        )
        self._check(result, error, f"读 ID {servo_id} addr {address}")
        return value

    def read2(self, servo_id: int, address: int) -> int:
        value, result, error = self.packet_handler.read2ByteTxRx(
            self.port_handler, servo_id, address
        )
        self._check(result, error, f"读 ID {servo_id} addr {address}")
        return value

    def write1(self, servo_id: int, address: int, value: int) -> None:
        result, error = self.packet_handler.write1ByteTxRx(
            self.port_handler, servo_id, address, value
        )
        self._check(result, error, f"写 ID {servo_id} addr {address}={value}")

    def write2(self, servo_id: int, address: int, value: int) -> None:
        result, error = self.packet_handler.write2ByteTxRx(
            self.port_handler, servo_id, address, value
        )
        self._check(result, error, f"写 ID {servo_id} addr {address}={value}")

    def read_servo(self, servo_id: int) -> dict[str, int | tuple[int, int]]:
        model = self.ping(servo_id)
        if model is None:
            raise RuntimeError(f"ID {servo_id} 未响应")
        min_limit = self.read2(servo_id, ADDR_MIN_LIMIT)
        max_limit = self.read2(servo_id, ADDR_MAX_LIMIT)
        homing_raw = self.read2(servo_id, ADDR_HOMING)
        return {
            "model": model,
            "limits": (min_limit, max_limit),
            "homing": decode_sign_magnitude(homing_raw),
            "torque": self.read1(servo_id, ADDR_TORQUE),
            "position": self.read2(servo_id, ADDR_PRESENT_POS),
            "voltage_raw": self.read1(servo_id, ADDR_PRESENT_VOLTAGE),
            "temperature_c": self.read1(servo_id, ADDR_PRESENT_TEMP),
            "moving": self.read1(servo_id, ADDR_MOVING),
        }


def scan_port(port: str, baudrate: int, max_id: int) -> PortScan:
    try:
        with ServoBus(port, baudrate) as bus:
            servos = {}
            for servo_id in range(1, max_id + 1):
                if bus.ping(servo_id) is not None:
                    servos[servo_id] = bus.read_servo(servo_id)
            return PortScan(port=port, servos=servos)
    except Exception as exc:
        return PortScan(port=port, servos={}, error=str(exc))


def print_scan(scan: PortScan) -> None:
    print(f"\n===== {scan.port} =====")
    if scan.error:
        print(f"打开/扫描失败: {scan.error}")
        return
    if not scan.servos:
        print("未发现舵机")
        return
    print(f"发现 ID: {sorted(scan.servos)}")
    for servo_id, info in sorted(scan.servos.items()):
        role = ROLE_LABELS[role_for_id(servo_id)]
        limits = info["limits"]
        model = MODEL_NAMES.get(info["model"], str(info["model"]))
        voltage = info["voltage_raw"] / 10.0
        calibrated = "已标定限位" if limits != FACTORY_LIMITS else "出厂限位"
        print(
            f"  ID {servo_id:>2} [{role}] model={model} "
            f"pos={info['position']} limits={limits} {calibrated} "
            f"homing={info['homing']} torque={info['torque']} "
            f"moving={info['moving']} temp={info['temperature_c']}C voltage={voltage:.1f}V"
        )


def print_summary(scans: list[PortScan]) -> None:
    seen = {}
    for scan in scans:
        for servo_id in scan.servos:
            seen.setdefault(role_for_id(servo_id), []).append((scan.port, servo_id))
    print("\n===== 汇总 =====")
    for role in ("arm", "chassis", "gimbal", "unknown"):
        pairs = seen.get(role, [])
        label = ROLE_LABELS[role]
        if pairs:
            text = ", ".join(f"{port}:ID{servo_id}" for port, servo_id in pairs)
            print(f"{label}: {text}")
        else:
            print(f"{label}: 未发现")
    if len(seen.get("arm", [])) < 6:
        print("⚠ 机械臂 ID 1-6 未全部发现,先检查串口/供电/接线。")
    if len(seen.get("chassis", [])) < 3:
        print("⚠ 底盘舵机 ID 7-9 未全部发现,先检查底盘总线。")

    for role in ("arm", "chassis"):
        expected = set(expected_ids_for_role(role))
        found = {servo_id for _port, servo_id in seen.get(role, [])}
        missing = sorted(expected - found)
        extra = sorted(found - expected)
        if not missing and not extra:
            print(f"{ROLE_LABELS[role]} ID 映射正常: {sorted(expected)}")
        if missing:
            print(f"⚠ {ROLE_LABELS[role]} 缺少 ID: {missing}")
        if extra:
            print(f"⚠ {ROLE_LABELS[role]} 出现非预期 ID: {extra}")


def print_sensor_checks(lidar_path: str, check_camera: bool) -> None:
    print("\n===== 传感器可见性检查 =====")
    lidar = Path(lidar_path)
    if lidar.exists():
        access = []
        if lidar.is_char_device():
            access.append("字符设备")
        if lidar.stat().st_mode:
            access.append("存在")
        print(f"激光雷达: {lidar_path} 可见 ({', '.join(access) or '存在'})")
    else:
        print(f"⚠ 激光雷达: 未找到 {lidar_path}")

    if not check_camera:
        return
    lsusb_text = run_lsusb()
    if lsusb_text and lsusb_mentions_orbbec(lsusb_text):
        print("奥比中光 Gemini335: lsusb 已发现 Orbbec/OBSENSOR/Gemini 设备")
    elif lsusb_text:
        print("⚠ 奥比中光 Gemini335: lsusb 未看到 Orbbec/OBSENSOR/Gemini")
    else:
        print("⚠ 奥比中光 Gemini335: 无法运行 lsusb 或无输出")

    video_devices = sorted(glob.glob("/dev/video*"))
    if video_devices:
        print(f"视频节点: {', '.join(video_devices)}")
    else:
        print("视频节点: 未发现 /dev/video* (Gemini335 用 SDK 枚举时不一定只看 video 节点)")


def load_arm_calibration(path: str) -> dict[str, MotorCalibration]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {
        name: MotorCalibration(
            id=int(item["id"]),
            drive_mode=int(item.get("drive_mode", 0)),
            homing_offset=int(item.get("homing_offset", 0)),
            range_min=int(item["range_min"]),
            range_max=int(item["range_max"]),
        )
        for name, item in raw.items()
    }


def build_arm_bus(port: str, calibration: dict[str, MotorCalibration]) -> FeetechMotorsBus:
    return FeetechMotorsBus(port=port, motors=ARM_MOTORS, calibration=calibration)


def print_calibrated_arm_state(port: str, calibration_path: str) -> None:
    calibration = load_arm_calibration(calibration_path)
    bus = build_arm_bus(port, calibration)
    bus.connect()
    try:
        degrees = bus.sync_read("Present_Position", ARM_JOINTS)
        gripper = bus.read("Present_Position", "gripper")
        raw = bus.sync_read("Present_Position", list(ARM_MOTORS), normalize=False)
        print("\n===== 机械臂标定角度读取 =====")
        print(f"串口: {port}")
        print(f"标定文件: {calibration_path}")
        for name in ARM_JOINTS:
            print(f"  {name:<14} {degrees[name]:>8.2f} deg   raw={raw[name]}")
        print(f"  {'gripper':<14} {gripper:>8.2f} %     raw={raw['gripper']}")
        print(f"  calibrated zero raw targets: {calibrated_zero_raw_targets(calibration)}")
    finally:
        bus.disconnect(disable_torque=True)


def configure_arm_for_position_mode(bus: FeetechMotorsBus, motors: list[str]) -> None:
    """切换位置模式并启用扭矩。

    扭矩写(Torque_Enable)走重试、失败即中断——扭矩是安全相关状态;
    Lock(addr 55, EEPROM 写保护)与运动无关,SCS 协议下 EEPROM 写偶发
    "no status packet"(写耗时超时),失败只告警不中断(10-15 真机: ID5 曾在此处
    无状态包,读回扭矩其实已启用——臂未动,是 Lock 写本身超时)。
    """

    def _lock_warn(motor: str, value: int) -> None:
        try:
            bus.write("Lock", motor, value, num_retry=2)
        except Exception as exc:
            print(f"  警告: {motor} 写 Lock={value} 失败(EEPROM 写保护位,不影响运动): {exc}")

    for motor in motors:
        bus.write("Torque_Enable", motor, TorqueMode.DISABLED.value, num_retry=2)
    for motor in motors:
        _lock_warn(motor, 0)
    for motor in motors:
        bus.write("Operating_Mode", motor, OperatingMode.POSITION.value)
        bus.write("Acceleration", motor, 20)
    for motor in motors:
        bus.write("Torque_Enable", motor, TorqueMode.ENABLED.value, num_retry=2)
    for motor in motors:
        _lock_warn(motor, 1)


def move_arm_to_calibrated_zero(
    port: str,
    calibration_path: str,
    step_deg: float,
    settle_s: float,
    include_gripper: bool,
    keep_torque: bool,
) -> None:
    calibration = load_arm_calibration(calibration_path)
    bus = build_arm_bus(port, calibration)
    motors = list(ARM_JOINTS)
    if include_gripper:
        motors.append("gripper")

    bus.connect()
    try:
        current = bus.sync_read("Present_Position", motors)
        target = {name: 0.0 for name in ARM_JOINTS if name in motors}
        if include_gripper:
            target["gripper"] = 50.0

        print("\n===== 移动机械臂到标定零点 =====")
        print(f"串口: {port}")
        print(f"标定文件: {calibration_path}")
        print("目标: 五个机械臂关节 -> 0.0 deg")
        if include_gripper:
            print("夹爪目标: 50% (显式启用 --include-gripper-zero)")
        else:
            print("夹爪: 保持不动")
        print("当前:")
        for name in motors:
            unit = "deg" if name in ARM_JOINTS else "%"
            print(f"  {name:<14} {current[name]:>8.2f} {unit}")

        configure_arm_for_position_mode(bus, motors)
        for step in interpolated_joint_steps(current, target, step_deg):
            bus.sync_write("Goal_Position", step)
            time.sleep(settle_s)

        final = bus.sync_read("Present_Position", motors)
        print("最终:")
        for name in motors:
            unit = "deg" if name in ARM_JOINTS else "%"
            print(f"  {name:<14} {final[name]:>8.2f} {unit}")
    finally:
        bus.disconnect(disable_torque=not keep_torque)


def watch_motion(port: str, baudrate: int, ids: list[int], seconds: float) -> None:
    if not ids:
        return
    print(f"\n===== 手动动一动监控 {port} ID {ids} =====")
    print("现在用手轻轻转动要测试的关节/底盘舵机,观察 Δ 是否变大。")
    with ServoBus(port, baudrate) as bus:
        first = {servo_id: bus.read2(servo_id, ADDR_PRESENT_POS) for servo_id in ids}
        low = dict(first)
        high = dict(first)
        deadline = time.time() + seconds
        while time.time() < deadline:
            parts = []
            for servo_id in ids:
                pos = bus.read2(servo_id, ADDR_PRESENT_POS)
                low[servo_id] = min(low[servo_id], pos)
                high[servo_id] = max(high[servo_id], pos)
                parts.append(f"ID{servo_id}:pos={pos} Δ={high[servo_id] - low[servo_id]}")
            print("  " + " | ".join(parts), flush=True)
            time.sleep(0.5)


def move_small_round_trip(
    port: str,
    baudrate: int,
    servos: dict[int, dict[str, int | tuple[int, int]]],
    ids: list[int],
    amplitude: int,
    settle_s: float,
    keep_torque: bool,
) -> None:
    if not ids:
        return
    print(f"\n===== 小幅运动测试 {port} ID {ids} =====")
    print(f"幅度 raw ±{amplitude}; 会回到起始位置。请确保机械臂/底盘离人和障碍物有距离。")
    with ServoBus(port, baudrate) as bus:
        try:
            for servo_id in ids:
                bus.write1(servo_id, ADDR_ACC, 20)
                bus.write1(servo_id, ADDR_TORQUE, 1)
            time.sleep(0.2)
            for servo_id in ids:
                info = servos[servo_id]
                position = int(info["position"])
                min_limit, max_limit = info["limits"]
                for target in motion_plan(position, amplitude, min_limit, max_limit):
                    print(f"  ID{servo_id}: {position} -> {target}")
                    bus.write2(servo_id, ADDR_GOAL_POS, target)
                    time.sleep(settle_s)
                final_pos = bus.read2(servo_id, ADDR_PRESENT_POS)
                print(f"  ID{servo_id}: final pos={final_pos}")
        finally:
            if not keep_torque:
                for servo_id in ids:
                    try:
                        bus.write1(servo_id, ADDR_TORQUE, 0)
                    except Exception as exc:
                        print(f"  ID{servo_id}: 断扭矩失败: {exc}")


def _enter_velocity_mode(bus: ServoBus, ids: list[int]) -> dict[int, tuple[int, int]]:
    """记录原(模式,扭矩)并切恒速模式(镜像 Rust 底盘节点 init_motors: 清零->解锁->模式1->上锁->扭矩)。"""
    original = {}
    for servo_id in ids:
        original[servo_id] = (bus.read1(servo_id, ADDR_MODE), bus.read1(servo_id, ADDR_TORQUE))
    for servo_id in ids:
        bus.write2(servo_id, ADDR_SPEED, encode_speed(0))
        bus.write1(servo_id, ADDR_LOCK, 0)
        bus.write1(servo_id, ADDR_MODE, VELOCITY_MODE)
        bus.write1(servo_id, ADDR_LOCK, 1)
        bus.write1(servo_id, ADDR_TORQUE, 1)
    time.sleep(0.2)
    return original


def _restore_wheel_state(
    bus: ServoBus,
    ids: list[int],
    original: dict[int, tuple[int, int]],
    keep_torque: bool,
) -> None:
    """停车(速度清零)并恢复原模式/扭矩。"""
    for servo_id in ids:
        try:
            bus.write2(servo_id, ADDR_SPEED, encode_speed(0))
        except Exception as exc:
            print(f"  ID{servo_id}: 停车失败: {exc}")
    time.sleep(0.3)
    for servo_id, (mode, torque) in original.items():
        try:
            bus.write1(servo_id, ADDR_LOCK, 0)
            bus.write1(servo_id, ADDR_MODE, mode)
            bus.write1(servo_id, ADDR_LOCK, 1)
            if not keep_torque:
                bus.write1(servo_id, ADDR_TORQUE, torque)
        except Exception as exc:
            print(f"  ID{servo_id}: 恢复模式失败: {exc}")


def rotate_chassis_in_place(
    port: str,
    baudrate: int,
    ids: list[int],
    turns: float,
    tick_rate: int,
    direction: str,
    poll_s: float = 0.1,
    keep_torque: bool = False,
) -> None:
    """让底盘原地旋转 turns 周(默认 2 周 = 720°)。

    三轮(Kiwi 布局)切恒速模式后写同一个 GOAL_SPEED,纯旋转即三轮等速同向;
    读回 PRESENT_SPEED 积分累计角度,到达目标角度后停车并恢复原模式/扭矩。
    方向: ccw=逆时针(正 tick),cw=顺时针。tick_rate 是目标轮速,上限 1500。
    """
    if not ids:
        raise RuntimeError("没有底盘舵机 ID,无法旋转")
    tick_rate = min(max(1, int(tick_rate)), MAX_ROTATE_TICK_RATE)
    signed_rate = tick_rate if direction == "ccw" else -tick_rate
    target_rad = turns * 2.0 * math.pi
    target_deg = turns * 360.0
    deadline = time.time() + rotation_duration_s(turns, tick_rate) * 2.5 + 15.0

    print(f"\n===== 底盘原地旋转 {turns:g} 周({target_deg:g}°,{direction}) =====")
    print(
        f"串口: {port}  轮 ID: {ids}  目标轮速: {tick_rate} ticks/s"
        f"(≈{tick_rate / ANGULAR_TICKS_PER_RADPS:.3f} rad/s)"
    )
    print(f"预计时长: {rotation_duration_s(turns, tick_rate):.1f}s  看门狗上限: {deadline - time.time():.0f}s")
    print("请再次确认机器人四周已清空、无人在旋转范围内。")

    start = time.time()
    with ServoBus(port, baudrate) as bus:
        original = _enter_velocity_mode(bus, ids)
        try:
            integrated = 0.0
            last = time.time()
            stall_deadline = None
            for servo_id in ids:
                bus.write2(servo_id, ADDR_SPEED, encode_speed(signed_rate))
            print("旋转开始...")

            while abs(integrated) < target_rad and time.time() < deadline:
                time.sleep(poll_s)
                now = time.time()
                dt = now - last
                last = now
                speeds = [decode_speed(bus.read2(sid, ADDR_PRESENT_SPEED)) for sid in ids]
                avg = sum(speeds) / len(speeds)
                integrated += avg / ANGULAR_TICKS_PER_RADPS * dt

                deg = integrated * 180.0 / math.pi
                print(
                    f"\r累计角度: {deg:+8.1f}° / {target_deg:+g}°   轮速 {speeds} ticks/s   ",
                    end="",
                    flush=True,
                )

                if abs(avg) < 0.1 * tick_rate:
                    if stall_deadline is None:
                        stall_deadline = now + 5.0
                    elif now > stall_deadline:
                        raise RuntimeError(
                            f"车轮 5s 无有效响应(平均 {avg:.0f} ticks/s),已紧急停车。"
                            "检查供电/扭矩/是否卡住。"
                        )
                else:
                    stall_deadline = None
            print()
        finally:
            _restore_wheel_state(bus, ids, original, keep_torque)

        if time.time() >= deadline and abs(integrated) < target_rad:
            raise RuntimeError(
                f"看门狗超时: 累计 {integrated * 180.0 / math.pi:.1f}° < 目标 {target_deg:g}°。"
                "轮速可能低于标定值,已停车。"
            )

    print(
        f"完成: 累计 {integrated * 180.0 / math.pi:.1f}°(目标 {target_deg:g}°),"
        f"用时 {time.time() - start:.1f}s"
    )


def drive_chassis(
    port: str,
    baudrate: int,
    ids: list[int],
    segments: list[tuple[float, float, float]],
    poll_s: float = 0.1,
    keep_torque: bool = False,
) -> None:
    """顺序执行直线运动段,每段 (vx_mps, vy_mps, duration_s),vx=前进、vy=左平移。

    按 Kiwi 正运动学把车身速度换算成三轮 tick 速率写入 GOAL_SPEED;
    读回 PRESENT_SPEED 反解车身速度积分,打印实测位移。到时间停车并恢复原状态。
    """
    if not ids:
        raise RuntimeError("没有底盘舵机 ID,无法驱动")
    for vx, vy, duration_s in segments:
        if duration_s < 0:
            raise ValueError("段时长必须 ≥ 0")

    print(f"\n===== 底盘直线运动 {len(segments)} 段 =====")
    print(f"串口: {port}  轮 ID: {ids}")
    for idx, (vx, vy, duration_s) in enumerate(segments, 1):
        print(f"  段{idx}: {segment_label(vx, vy)}  vx={vx:+.3f} vy={vy:+.3f} m/s × {duration_s:g}s")
    print("请再次确认机器人行进路径上已清空、无人在移动范围内。")

    start = time.time()
    integrated_x = 0.0
    integrated_y = 0.0
    with ServoBus(port, baudrate) as bus:
        original = _enter_velocity_mode(bus, ids)
        try:
            for seg_idx, (vx, vy, duration_s) in enumerate(segments, 1):
                rates = wheel_tick_rates(vx, vy, 0.0, ids)
                for sid, rate in rates.items():
                    bus.write2(sid, ADDR_SPEED, encode_speed(rate))
                command_mag = max(abs(rate) for rate in rates.values())
                seg_end = time.time() + duration_s
                last = time.time()
                stall_deadline = None
                print(f"段{seg_idx} {segment_label(vx, vy)}开始({duration_s:g}s)...")
                while time.time() < seg_end:
                    time.sleep(poll_s)
                    now = time.time()
                    dt = now - last
                    last = now
                    speeds = {
                        sid: decode_speed(bus.read2(sid, ADDR_PRESENT_SPEED)) for sid in ids
                    }
                    fbx, fby, _ = body_velocity_from_ticks(speeds)
                    integrated_x += fbx * dt
                    integrated_y += fby * dt
                    print(
                        f"\r  实测位移 x={integrated_x:+7.3f}m y={integrated_y:+7.3f}m"
                        f"  轮速 {[speeds[sid] for sid in ids]}",
                        end="",
                        flush=True,
                    )
                    avg = sum(abs(speed) for speed in speeds.values()) / len(ids)
                    if command_mag > 0 and avg < 0.1 * command_mag:
                        if stall_deadline is None:
                            stall_deadline = now + 5.0
                        elif now > stall_deadline:
                            raise RuntimeError(
                                f"段{seg_idx} 车轮 5s 无有效响应(平均 {avg:.0f} ticks/s),已紧急停车。"
                                "检查供电/扭矩/是否卡住。"
                            )
                    else:
                        stall_deadline = None
                print()
        finally:
            _restore_wheel_state(bus, ids, original, keep_torque)

    expected_x = sum(vx * duration_s for vx, _vy, duration_s in segments)
    expected_y = sum(vy * duration_s for _vx, vy, duration_s in segments)
    print(
        f"完成: 实测位移 x={integrated_x:+.3f}m y={integrated_y:+.3f}m"
        f"(指令 {expected_x:+.3f}/{expected_y:+.3f}m),用时 {time.time() - start:.1f}s"
    )


def select_chassis_scan(scans: list[PortScan], port_arg: str | None) -> tuple[PortScan, list[int]]:
    """从扫描结果中选出底盘串口并返回 (scan, 底盘舵机 ID)。"""
    port = port_arg
    if port is None:
        for scan in scans:
            if set(range(7, 10)).issubset(scan.servos):
                port = scan.port
                break
    if not port:
        raise SystemExit("没有找到包含 ID 7-9 的底盘串口。请用 --rotate-port/--drive-port 指定。")
    scan = next(item for item in scans if item.port == port)
    ids = ids_for_roles(scan.servos, {"chassis"})
    if len(ids) != 3:
        raise SystemExit(f"底盘串口 {port} 上只发现底盘舵机 ID {ids},需要 7/8/9 齐全。")
    return scan, ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="扫描并测试 SO101 机械臂(ID 1-6)、底盘舵机(ID 7-9)、雷达和 Gemini335。默认不运动。"
    )
    parser.add_argument("ports", nargs="*", help="串口,默认扫描 /dev/ttyACM*")
    parser.add_argument("--baudrate", type=int, default=1_000_000, help="默认 1000000")
    parser.add_argument("--max-id", type=int, default=16, help="扫描最大 ID,默认 16")
    parser.add_argument(
        "--roles",
        default="arm,chassis",
        help="测试角色: arm,chassis,gimbal,unknown 的逗号列表; 默认 arm,chassis",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="扫描后进入手动动一动监控,不会主动运动",
    )
    parser.add_argument("--watch-seconds", type=float, default=8.0, help="手动监控秒数")
    motion_group = parser.add_mutually_exclusive_group()
    motion_group.add_argument(
        "--move",
        action="store_true",
        help="主动做小幅往返运动。默认关闭; 确认 ID 映射正确后再加。",
    )
    motion_group.add_argument(
        "--rotate",
        action="store_true",
        help="让底盘原地旋转 --rotate-turns 周(恒速模式驱动三轮,读回轮速积分定角度)。",
    )
    motion_group.add_argument(
        "--drive",
        nargs=2,
        type=float,
        metavar=("FORWARD_SEC", "RIGHT_SEC"),
        help="底盘直线运动: 先前进 FORWARD_SEC 秒,再向右平移 RIGHT_SEC 秒(RIGHT_SEC 为负=向左)。",
    )
    parser.add_argument(
        "--drive-speed",
        type=float,
        default=0.05,
        help="直线运动速度 m/s,默认 0.05。",
    )
    parser.add_argument(
        "--drive-port",
        default=None,
        help="底盘串口(直线运动用)。未指定时自动选择扫到 ID 7-9 的 /dev/ttyACM*。",
    )
    parser.add_argument(
        "--rotate-turns",
        type=float,
        default=2.0,
        help="旋转圈数,默认 2(720°)。",
    )
    parser.add_argument(
        "--rotate-tick-rate",
        type=int,
        default=500,
        help=f"目标轮速 ticks/s,默认 500(≈0.30 rad/s),上限 {MAX_ROTATE_TICK_RATE}。",
    )
    parser.add_argument(
        "--rotate-direction",
        choices=("ccw", "cw"),
        default="ccw",
        help="旋转方向: ccw=逆时针(默认)/cw=顺时针。",
    )
    parser.add_argument(
        "--rotate-port",
        default=None,
        help="底盘串口。未指定时自动选择扫到 ID 7-9 的 /dev/ttyACM*。",
    )
    parser.add_argument("--rotate-poll-s", type=float, default=0.1, help="轮速积分采样间隔,默认 0.1s")
    parser.add_argument("--amplitude", type=int, default=30, help="运动幅度 raw encoder ticks")
    parser.add_argument("--settle-s", type=float, default=0.6, help="每个目标等待秒数")
    parser.add_argument("--keep-torque", action="store_true", help="运动后保持扭矩")
    parser.add_argument("--lidar", default="/dev/ttyUSB0", help="激光雷达串口,默认 /dev/ttyUSB0")
    parser.add_argument(
        "--skip-sensors",
        action="store_true",
        help="跳过 /dev/ttyUSB0 和 Gemini335 可见性检查",
    )
    parser.add_argument(
        "--arm-calibration",
        default=str(SCRIPT_DIR / ".calibration" / "SO101_1.14x.json"),
        help="机械臂标定文件,默认 .calibration/SO101_1.14x.json",
    )
    parser.add_argument(
        "--arm-port",
        default=None,
        help="机械臂串口。未指定时自动选择扫到 ID 1-6 的 /dev/ttyACM*。",
    )
    parser.add_argument(
        "--arm-calibrated-read",
        action="store_true",
        help="用标定文件读取并打印机械臂当前角度,不运动。",
    )
    parser.add_argument(
        "--arm-zero",
        action="store_true",
        help="使用标定文件把五个机械臂关节移动到 0 度。需要同时加 --i-understand-arm-zero。",
    )
    parser.add_argument(
        "--i-understand-arm-zero",
        action="store_true",
        help="确认已清空机械臂周围空间,并理解标定零点不一定是安全 home pose。",
    )
    parser.add_argument(
        "--zero-step-deg",
        type=float,
        default=3.0,
        help="标定零点移动插值步长,默认每步最多 3 度。",
    )
    parser.add_argument(
        "--include-gripper-zero",
        action="store_true",
        help="同时把夹爪移动到 50%%。默认不动夹爪。",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    roles = {item.strip() for item in args.roles.split(",") if item.strip()}
    invalid_roles = roles - {"arm", "chassis", "gimbal", "unknown"}
    if invalid_roles:
        raise SystemExit(f"未知 roles: {sorted(invalid_roles)}")

    ports = args.ports or sorted(glob.glob("/dev/ttyACM*"))
    if not ports:
        print("⚠ 未找到 /dev/ttyACM*。跳过舵机扫描,请确认舵机 USB 总线已连接。")

    scans = [scan_port(port, args.baudrate, args.max_id) for port in ports]
    for scan in scans:
        print_scan(scan)
    if scans:
        print_summary(scans)
    if not args.skip_sensors:
        print_sensor_checks(args.lidar, check_camera=True)

    arm_port = args.arm_port
    if arm_port is None:
        for scan in scans:
            if set(range(1, 7)).issubset(scan.servos):
                arm_port = scan.port
                break

    if args.arm_calibrated_read or args.arm_zero:
        if not arm_port:
            raise SystemExit("没有找到包含 ID 1-6 的机械臂串口。请用 --arm-port /dev/ttyACM? 指定。")
        if args.arm_calibrated_read:
            print_calibrated_arm_state(arm_port, args.arm_calibration)
        if args.arm_zero:
            if not args.i_understand_arm_zero:
                raise SystemExit(
                    "--arm-zero 会让真实机械臂运动。请先清空周围空间,确认标定文件正确,然后加 "
                    "--i-understand-arm-zero。"
                )
            move_arm_to_calibrated_zero(
                arm_port,
                args.arm_calibration,
                args.zero_step_deg,
                args.settle_s,
                args.include_gripper_zero,
                args.keep_torque,
            )

    if args.rotate:
        if args.rotate_turns <= 0:
            raise SystemExit("--rotate-turns 必须 > 0")
        _scan, chassis_ids = select_chassis_scan(scans, args.rotate_port)
        rotate_chassis_in_place(
            _scan.port,
            args.baudrate,
            chassis_ids,
            args.rotate_turns,
            args.rotate_tick_rate,
            args.rotate_direction,
            poll_s=args.rotate_poll_s,
            keep_torque=args.keep_torque,
        )
        return 0

    if args.drive:
        forward_s, right_s = args.drive
        if forward_s < 0:
            raise SystemExit("--drive 前进秒数必须 ≥ 0")
        if forward_s == 0 and right_s == 0:
            raise SystemExit("--drive 两个秒数不能都为 0")
        if args.drive_speed <= 0:
            raise SystemExit("--drive-speed 必须 > 0")
        segments = [(args.drive_speed, 0.0, forward_s)]
        if right_s != 0:
            # 右平移 = vy 为负(导航键盘约定 E=右); RIGHT_SEC 为负时向左
            lateral = -args.drive_speed if right_s > 0 else args.drive_speed
            segments.append((0.0, lateral, abs(right_s)))
        _scan, chassis_ids = select_chassis_scan(scans, args.drive_port)
        drive_chassis(
            _scan.port,
            args.baudrate,
            chassis_ids,
            segments,
            poll_s=args.rotate_poll_s,
            keep_torque=args.keep_torque,
        )
        return 0

    for scan in scans:
        ids = ids_for_roles(scan.servos, roles)
        if args.watch:
            watch_motion(scan.port, args.baudrate, ids, args.watch_seconds)
        if args.move:
            move_small_round_trip(
                scan.port,
                args.baudrate,
                scan.servos,
                ids,
                args.amplitude,
                args.settle_s,
                args.keep_torque,
            )

    print("\n完成。默认/普通测试不代表负载能力,只证明串口通信和舵机基础响应。")
    return 0



import glob,subprocess
def _base(p):
    if subprocess.run(['fuser',p],capture_output=True).returncode==0:return False  # busy (arm bus held by the motion daemon): never open it
    try:
        with ServoBus(p) as b:return all(b.ping(i) is not None for i in (7,8,9))
    except Exception:return False
def _pick(env,test):
    """ARM_PORT/BASE_PORT env wins; else the single matching bus. Several matches (e.g. a 2nd arm board plugged in) -> refuse instead of guessing."""
    if os.environ.get(env):return os.environ[env]
    m=[p for p in sorted(glob.glob('/dev/serial/by-id/usb-1a86*')) if test(p)]
    if len(m)!=1:raise SystemExit(f'{env}: {len(m)} matching buses {m}; set {env}=/dev/serial/by-id/...')
    return m[0]
port=_pick('BASE_PORT',_base)
if subprocess.run(['fuser',port],capture_output=True).returncode==0:raise SystemExit('base port busy')
sys.stdout=sys.stderr
rotate_chassis_in_place(port,1_000_000,[7,8,9],float(sys.argv[2])/360,500,sys.argv[1])
