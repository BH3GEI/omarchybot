"""Synthetic check of dora-object-to-pose under dora 1.0.1 + our CAMERA_PITCH convention (no camera needed).
Floor at 1.0 m, a 0.10 x 0.08 m block at 0.5 m whose centre is at pixel (600,300). Expected xyz_cam ~ [x,y,0.5]."""
import time, json, numpy as np, pyarrow as pa
from dora import Node
W, H, fx, fy, cx, cy = 848, 480, 430., 430., 424., 240.
node = Node(); sent = False; t0 = time.time()
D = np.full((H, W), 1000, np.uint16)
u0, v0 = 600, 300; hw, hh = int(.05 * fx / .5), int(.04 * fy / .5)
D[v0 - hh:v0 + hh, u0 - hw:u0 + hw] = 500
exp = [(u0 - cx) * .5 / fx, (v0 - cy) * .5 / fy, .5]
for ev in node:
    if ev['type'] != 'INPUT':
        continue
    if ev['id'] == 'tick' and not sent:
        node.send_output('depth', pa.array(D.ravel()), {'width': W, 'height': H, 'focal': [int(fx), int(fy)], 'resolution': [int(cx), int(cy)], 'seq': 1})
        b = [u0 - hw - 10, v0 - hh - 10, u0 + hw + 10, v0 + hh + 10]  # box a bit larger than the block (floor visible)
        node.send_output('boxes2d', pa.array(np.array(b, np.int64)), {'seq': 1}); sent = True
    elif ev['id'] == 'pose':
        p = ev['value'].to_numpy(); print('RESULT', json.dumps(dict(raw=p.round(4).tolist(), cam=[round(-p[1], 4), round(-p[0], 4), round(-p[2], 4)], expected=[round(v, 4) for v in exp], meta=ev['metadata'])), flush=True)
        break
