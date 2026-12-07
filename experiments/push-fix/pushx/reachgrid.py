"""推动作低位接触点的 IK 可达表（只算运动学）：x（臂坐标，m）× 接触高度（离地）→ 能解的俯角列表。"""
import sys;sys.path[:0]=['harness','.']
import numpy as np,kin
from geom import Model,FLOOR_Z
from motion import Motion
m=Model();mo=Motion(None,m)
rest=m.arm.raw(np.array([0,kin.REST['2'],kin.REST['3'],kin.REST['4'],0]));rest['6']=2045
P=[-0.4,-0.2,0.0,0.2,0.4,0.6,0.8,1.05,1.25,1.45]
print('FLOOR_Z',FLOOR_Z,'pitches',P)
for y in (0.0,-0.04):
  for x in np.arange(0.12,0.42,0.02):
    row=[]
    for dz in (0.02,0.03,0.04,0.05,0.07):
      ok=[]
      for p in P:
        try:mo.solve(np.array([x,y,FLOOR_Z+dz]),p,raw=rest);ok.append(p)
        except ValueError as e:pass
      row.append(','.join(f'{q:g}' for q in ok) or '-')
    print(f'y={y:+.2f} x={x:.2f}',' | '.join(f'{r:22s}' for r in row))
