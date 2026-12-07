"""Persistent exposure-settled RGB camera; images travel through Dora."""
import cv2,pyarrow as pa
from dora import Node
node=Node();cap=cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,640);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
try:
    for _ in range(45):
        ok,im=cap.read()
        if not ok:raise RuntimeError('camera startup read failed')
    for event in node:
        if event['type']=='STOP':break
        if event['type']!='INPUT':continue
        for _ in range(4):ok,im=cap.read()
        if not ok:raise RuntimeError('camera read failed')
        ok,jpg=cv2.imencode('.jpg',im)
        if not ok:raise RuntimeError('JPEG encode failed')
        node.send_output('image',pa.array(jpg.reshape(-1),type=pa.uint8()))
finally:cap.release()
