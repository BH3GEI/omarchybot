"""On-B YOLO benchmark + COCO coverage of our objects. Run on B in ~/.venvs/hub-vision:
  bench_yolo.py export                 yolov8n.pt -> ONNX at 640 and 320 (weights in ~/hub-vision/weights)
  bench_yolo.py speed [model ...]      median/p90 latency per frame over the frames dir (warm, 3 passes)
  bench_yolo.py cover [model] [conf]   per-image detections -> JSON lines (for the hit-rate table)
"""
import sys, os, time, json, glob
import numpy as np
from PIL import Image
W = os.path.expanduser('~/hub-vision/weights'); FR = os.path.expanduser('~/hub-vision/frames')
frames = sorted(glob.glob(FR + '/*.jpg'))


def load(m):
    from ultralytics import YOLO
    return YOLO(m if '/' in m else f'{W}/{m}', task='detect')


if sys.argv[1] == 'export':
    from ultralytics import YOLO
    os.chdir(W)
    m = YOLO(f'{W}/yolov8n.pt')
    for sz in (640, 320):
        p = m.export(format='onnx', imgsz=sz, simplify=True, opset=17)
        os.replace(p, f'{W}/yolov8n_{sz}.onnx')
    print('exported')
elif sys.argv[1] == 'speed':
    imgs = [np.asarray(Image.open(f).convert('RGB')) for f in frames[:12]]
    for name in sys.argv[2:]:
        m = load(name); kw = dict(imgsz=320) if name.endswith('.pt') and '320' in os.environ.get('PT_SZ', '') else {}
        m(imgs[0], verbose=False, **kw)
        ts = []
        for _ in range(3):
            for im in imgs:
                t = time.perf_counter(); m(im, verbose=False, **kw); ts.append((time.perf_counter() - t) * 1000)
        print(json.dumps(dict(model=name, threads=os.environ.get('OMP_NUM_THREADS'), n=len(ts), med_ms=round(float(np.median(ts)), 1),
                              p90_ms=round(float(np.percentile(ts, 90)), 1))), flush=True)
elif sys.argv[1] == 'cover':
    m = load(sys.argv[2] if len(sys.argv) > 2 else 'yolov8n.pt'); conf = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
    for f in frames:
        r = m(np.asarray(Image.open(f).convert('RGB')), verbose=False, conf=conf)[0]
        print(json.dumps(dict(img=os.path.basename(f), det=[[r.names[int(c)], round(float(s), 2), [int(v) for v in b]]
              for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)])), flush=True)
