# Runs ON A (via remote.py stdin): send one segment command to explorer and wait for its result.
# usage: python3 - '<json cmd without id>' [timeout_s]
import json, os, subprocess, sys, time
def foreign():  # dora-control controller (runtime.py) would fight for the chassis bus
    return subprocess.run(["pgrep", "-f", "python3.11 runtime.py"], capture_output=True).returncode == 0
D = "/tmp/mapA"
c = json.loads(sys.argv[1]); to = float(sys.argv[2]) if len(sys.argv) > 2 else 90
c["id"] = int(time.time() * 1000)
if foreign():
    print("REFUSED: dora-control runtime.py is running on A"); sys.exit(1)
tmp = D + "/cmd.json.tmp"
json.dump(c, open(tmp, "w")); os.replace(tmp, D + "/cmd.json")
t0 = time.time(); last = None
while time.time() - t0 < to:
    time.sleep(0.5)
    try: s = json.load(open(D + "/status.json"))
    except Exception: continue
    if foreign():
        json.dump({"id": c["id"] + 1, "op": "stop"}, open(tmp, "w")); os.replace(tmp, D + "/cmd.json")
        print("ABORTED: dora-control runtime.py appeared on A (chassis bus conflict)"); time.sleep(0.6); break
    if s.get("seg_id") != c["id"]: continue
    if s["result"] != "running":
        break
s = json.load(open(D + "/status.json"))
p = s.get("pose") or {}
print(json.dumps({"cmd": c, "result": s.get("result"), "odom": [round(v, 3) for v in (s.get("odom") or [])],
                  "pose": {k: round(v, 3) for k, v in p.items()}, "match": s.get("match"),
                  "slam": s.get("slam"), "front": round(s["front"], 2), "nearest": round(s["nearest"], 2),
                  "nearest_deg": s.get("nearest_deg") and round(s["nearest_deg"]), "safety": s.get("safety"),
                  "elapsed": round(time.time() - t0, 1)}))
