#!/usr/bin/env python3
"""Fetch the current room_20261028 map from A and render PNG (+robot pose, latest scan).
usage: python3 mapping/view.py [out.png]"""
import json, math, subprocess, sys, os
import numpy as np
from PIL import Image, ImageDraw
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PFX = "~/adora_nano_dora_navigation/mapping/maps/room_20261028"
def rr(cmd, binary=False):
    return subprocess.run([sys.executable, "remote.py", "A", cmd], cwd=ROOT, capture_output=True,
                          stdin=subprocess.DEVNULL).stdout
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "preview.png")
pgm = rr(f"cat {PFX}.pgm"); yml = rr(f"cat {PFX}.yaml").decode()
st = json.loads(rr("cat /tmp/mapA/status.json") or "{}")
sc = json.loads(rr("cat /tmp/mapA/scan.json") or "{}")
# parse binary P5 pgm
parts = []; i = 0
while len(parts) < 4:
    while pgm[i:i+1].isspace(): i += 1
    if pgm[i:i+1] == b"#":
        while pgm[i:i+1] != b"\n": i += 1
        continue
    j = i
    while not pgm[j:j+1].isspace(): j += 1
    parts.append(pgm[i:j]); i = j
i += 1
w, h = int(parts[1]), int(parts[2])
img = np.frombuffer(pgm[i:i+w*h], dtype=np.uint8).reshape(h, w)
meta = {}
for line in yml.splitlines():
    if ":" in line:
        k, v = line.split(":", 1); meta[k.strip()] = v.strip()
res = float(meta["resolution"]); org = [float(x) for x in meta["origin"].strip("[]").split(",")]
S = 8
im = Image.fromarray(img).convert("RGB").resize((w * S, h * S), Image.NEAREST)
d = ImageDraw.Draw(im)
def px(x, y): return ((x - org[0]) / res * S, (h - (y - org[1]) / res) * S)
p = st.get("pose")
if p:
    cx, cy = px(p["x"], p["y"])
    if sc.get("pts"):
        for a, r in sc["pts"]:
            lx = 0.14 + r * math.cos(a); ly = r * math.sin(a)
            wx = p["x"] + lx * math.cos(p["yaw"]) - ly * math.sin(p["yaw"])
            wy = p["y"] + lx * math.sin(p["yaw"]) + ly * math.cos(p["yaw"])
            qx, qy = px(wx, wy); d.ellipse([qx-2, qy-2, qx+2, qy+2], fill=(255, 0, 0))
    d.ellipse([cx-6, cy-6, cx+6, cy+6], outline=(0, 0, 255), width=2)
    d.line([cx, cy, cx + 20*math.cos(p["yaw"]), cy - 20*math.sin(p["yaw"])], fill=(0, 0, 255), width=3)
# 1 m grid ticks
for gx in range(int(org[0]) - 1, int(org[0] + w*res) + 2):
    a = px(gx, 0)[0]; d.line([a, 0, a, h*S], fill=(200, 230, 200))
for gy in range(int(org[1]) - 1, int(org[1] + h*res) + 2):
    b = px(0, gy)[1]; d.line([0, b, w*S, b], fill=(200, 230, 200))
im.save(out)
print(json.dumps({"size": [w, h], "res": res, "origin": org, "pose": p, "png": out,
                  "occupied": int((img < 50).sum()), "free": int((img > 250).sum())}))
