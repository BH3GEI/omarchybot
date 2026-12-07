"""Loopback camera for flow-sim.yml: synthetic 640x480 JPEG (grey floor + a purple 'duck' that drifts)."""
import io,time,pyarrow as pa
from PIL import Image,ImageDraw
from dora import Node
node=Node();n=0
for ev in node:
    if ev['type']=='STOP':break
    if ev['type']!='INPUT':continue
    n+=1;im=Image.new('RGB',(640,480),(120,118,110));d=ImageDraw.Draw(im)
    x=300+int(40*((n//10)%5));d.ellipse([x,300,x+40,336],fill=(120,40,200))
    b=io.BytesIO();im.save(b,'JPEG',quality=80)
    node.send_output('image',pa.array(memoryview(b.getvalue()).tolist(),type=pa.uint8()))
