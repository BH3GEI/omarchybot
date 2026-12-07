#!/usr/bin/env python3
"""Guarded velocity source for lidar mapping (dora node).

Executes one motion segment at a time from /tmp/mapA/cmd.json, written
atomically by the operator:
  {"id": N, "op": "rotate", "rad": 1.0}     rotate in place by rad (+ = CCW)
  {"id": N, "op": "fwd", "m": 0.3}          drive forward m metres (no reverse)
  {"id": N, "op": "stop"}                   hold zero
  {"id": N, "op": "save"}                   emit SaveMap to karto (map snapshot)
A new id preempts the running segment. Speeds are hard-capped.

Safety gates (any -> zero velocity, segment aborted):
  * forward: lidar point in the travel corridor closer than HARD_STOP (0.30 m),
    soft-ends the leg at SOFT_STOP (0.45 m)
  * rotate: any visible lidar point closer than ROT_STOP
  * karto SafetyStop, stale lidar/odom (>0.6 s), segment timeout
Status -> /tmp/mapA/status.json, latest scan -> /tmp/mapA/scan.json.
"""
import json, math, os, time
import pyarrow as pa
from dora import Node

D = "/tmp/mapA"
os.makedirs(D, exist_ok=True)
MAX_V, MAX_W = 0.05, 0.25          # task caps are 0.06 / 0.3
ACC_V, ACC_W = 0.05, 0.25          # per second ramp
HARD_STOP, SOFT_STOP = 0.30, 0.45
CORR_W = float(os.environ.get("CORRIDOR_HALF_WIDTH", "0.22"))
ROT_STOP = float(os.environ.get("ROT_STOP", "0.22"))
SELF_R = float(os.environ.get("SELF_FILTER_R", "0.12"))   # ignore returns closer than this (self)
LIDAR_X = 0.14
# robot's own structure seen by the lidar at bearing ~97-110 deg, r ~0.23 m (verified: bearing
# stays fixed while the base rotates) -> ignored for the safety gates
SELF_SECTOR = (math.radians(90), math.radians(118), 0.32)


def u8(obj):
    return pa.array(list(json.dumps(obj).encode()), type=pa.uint8())


def decode(v):
    try:
        return json.loads(bytes(v.to_numpy(zero_copy_only=False).astype("uint8")).decode())
    except Exception:
        return None


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def write(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


class S:
    odom = None; odom_t = 0.0; scan_t = 0.0
    front = float("inf"); nearest = float("inf"); nearest_ang = None
    pose = None; slam = None; safety = None
    seg = None; seg_id = None; result = {}
    v = 0.0; w = 0.0; last_scan_dump = 0.0; scan = None


def handle_scan(m):
    S.scan_t = time.monotonic()
    a0, inc = m["angle_min"], m["angle_increment"]
    front, near, near_a = float("inf"), float("inf"), None
    pts = []
    for i, r in enumerate(m["ranges"]):
        if not (r and math.isfinite(r)) or r < SELF_R or r > 12:
            continue
        a = a0 + i * inc
        if SELF_SECTOR[0] <= a <= SELF_SECTOR[1] and r < SELF_SECTOR[2]:
            continue
        x, y = r * math.cos(a), r * math.sin(a)
        pts.append((round(a, 3), round(r, 3)))
        if r < near:
            near, near_a = r, a
        if x > 0 and abs(y) < CORR_W and x < front:
            front = x
    S.front, S.nearest, S.nearest_ang = front, near, near_a
    S.scan = {"angle_min": a0, "angle_increment": inc, "n": len(m["ranges"]), "pts": pts}


def start_seg(c):
    S.seg_id = c.get("id")
    op = c.get("op")
    if op in ("rotate", "fwd") and S.odom is None:
        S.result[S.seg_id] = "rejected: no odom"; S.seg = None; return
    if op == "rotate":
        rad = max(-6.4, min(6.4, float(c["rad"])))
        S.seg = {"op": op, "goal": rad, "done": 0.0, "prev_yaw": S.odom[2],
                 "rot_stop": max(0.18, float(c.get("rot_stop", ROT_STOP))),
                 "deadline": time.monotonic() + abs(rad) / MAX_W * 2.5 + 5}
    elif op == "fwd":
        m = max(0.0, min(1.0, float(c["m"])))
        S.seg = {"op": op, "goal": m, "x0": S.odom[0], "y0": S.odom[1],
                 "deadline": time.monotonic() + m / MAX_V * 2.5 + 5}
    else:
        S.seg = None
        S.result[S.seg_id] = "ok" if op in ("stop", "save") else f"unknown op {op}"
    if S.seg:
        S.result[S.seg_id] = "running"


def end_seg(why):
    S.result[S.seg_id] = why
    S.seg = None


def control(now):
    """Return target (v, w)."""
    if S.seg is None:
        return 0.0, 0.0
    if S.safety:
        end_seg("abort: karto SafetyStop " + str(S.safety)); return 0.0, 0.0
    if now - S.scan_t > 0.6 or now - S.odom_t > 0.6:
        end_seg("abort: stale lidar/odom"); return 0.0, 0.0
    if now > S.seg["deadline"]:
        end_seg("abort: timeout"); return 0.0, 0.0
    sg = S.seg
    if sg["op"] == "rotate":
        sg["done"] += wrap(S.odom[2] - sg["prev_yaw"]); sg["prev_yaw"] = S.odom[2]
        rem = sg["goal"] - sg["done"]
        if S.nearest < sg["rot_stop"]:
            end_seg(f"abort: obstacle {S.nearest:.2f} m at {math.degrees(S.nearest_ang or 0):.0f} deg"); return 0.0, 0.0
        if abs(rem) < 0.02:
            end_seg("ok"); return 0.0, 0.0
        return 0.0, math.copysign(min(MAX_W, max(0.06, abs(rem) * 0.8)), rem)
    if sg["op"] == "fwd":
        d = math.hypot(S.odom[0] - sg["x0"], S.odom[1] - sg["y0"])
        rem = sg["goal"] - d
        if S.front < HARD_STOP:
            end_seg(f"abort: HARD front {S.front:.2f} m"); return 0.0, 0.0
        if S.front < SOFT_STOP:
            end_seg(f"ok-short: front {S.front:.2f} m after {d:.2f} m"); return 0.0, 0.0
        if rem < 0.01:
            end_seg("ok"); return 0.0, 0.0
        return min(MAX_V, max(0.015, rem * 0.8)), 0.0
    return 0.0, 0.0


def ramp(cur, tgt, step):
    if tgt == 0.0:
        return 0.0 if abs(cur) <= step * 3 else cur - math.copysign(step * 3, cur)
    return cur + max(-step, min(step, tgt - cur))


def main():
    node = Node()
    cmd_path = D + "/cmd.json"
    last_mtime = None
    # ignore any stale command file from a previous run
    if os.path.exists(cmd_path):
        last_mtime = os.path.getmtime(cmd_path)
    tprev = time.monotonic()
    for ev in node:
        if ev["type"] != "INPUT":
            continue
        iid = ev["id"]
        if iid == "LaserScan":
            m = decode(ev["value"])
            if m: handle_scan(m)
            continue
        if iid == "Odometry":
            m = decode(ev["value"])
            if m:
                p = m["pose"]["pose"]
                yaw = 2 * math.atan2(p["orientation"]["z"], p["orientation"]["w"])
                S.odom = (p["position"]["x"], p["position"]["y"], yaw); S.odom_t = time.monotonic()
            continue
        if iid == "CorrectedPose":
            m = decode(ev["value"])
            if m and not m.get("predicted"): S.pose = m
            continue
        if iid == "SlamStatus":
            m = decode(ev["value"])
            if m:
                S.slam = m
            continue
        if iid == "SafetyStop":
            S.safety = decode(ev["value"]) or True
            continue
        if iid != "tick":
            continue
        now = time.monotonic(); dt = now - tprev; tprev = now
        try:
            mt = os.path.getmtime(cmd_path)
        except OSError:
            mt = None
        if mt is not None and mt != last_mtime:
            last_mtime = mt
            try:
                c = json.load(open(cmd_path))
                if c.get("id") != S.seg_id:
                    S.safety = None if c.get("op") == "clear" else S.safety
                    if c.get("op") == "save":
                        node.send_output("SaveMap", u8({"save": True}))
                    start_seg(c)
            except Exception as e:
                S.result["parse"] = str(e)
        tv, tw = control(now)
        S.v = ramp(S.v, tv, ACC_V * dt)
        S.w = ramp(S.w, tw, ACC_W * dt)
        S.v = max(0.0, min(MAX_V, S.v)); S.w = max(-MAX_W, min(MAX_W, S.w))
        node.send_output("CmdVelTwist", u8({"linear": {"x": S.v, "y": 0.0, "z": 0.0},
                                            "angular": {"x": 0.0, "y": 0.0, "z": S.w}}))
        write(D + "/status.json", {
            "t": time.time(), "odom": S.odom, "pose": S.pose and S.pose["pose"],
            "match": S.pose and S.pose.get("match_response"), "slam": S.slam,
            "safety": S.safety, "front": S.front, "nearest": S.nearest,
            "nearest_deg": None if S.nearest_ang is None else math.degrees(S.nearest_ang),
            "seg_id": S.seg_id, "seg": S.seg and {k: S.seg[k] for k in ("op", "goal")},
            "result": S.result.get(S.seg_id), "v": S.v, "w": S.w,
            "scan_age": now - S.scan_t, "odom_age": now - S.odom_t})
        if S.scan and now - S.last_scan_dump > 1.0:
            S.last_scan_dump = now
            write(D + "/scan.json", dict(S.scan, odom=S.odom))


if __name__ == "__main__":
    main()
