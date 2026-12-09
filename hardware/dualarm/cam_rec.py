"""Record one V4L2 camera at FPS for SECS seconds to OUT (mp4) and save a jpg every 4 frames (for a contact sheet).
usage: python3 cam_rec.py DEV SECS FPS OUT       e.g. python3 cam_rec.py 12 612 1 /tmp/dual/run_a.mp4
A camera can be opened by one process only."""
import cv2, sys, time
dev, secs, fps, out = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
c = cv2.VideoCapture(dev, cv2.CAP_V4L2); w = None
for _ in range(10): c.read()
t0 = time.time(); k = 0
while time.time() - t0 < secs:
    ok, f = c.read()
    if not ok or time.time() - t0 < k / fps: continue
    f = cv2.resize(f, (480, 360)); cv2.putText(f, f'{time.time() - t0:5.1f}s', (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    if w is None: w = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'mp4v'), fps, (480, 360))
    w.write(f); k += 1
    if k % int(fps * 4) == 1: cv2.imwrite(out.replace('.mp4', f'_{k:04d}.jpg'), f)
if w: w.release()
