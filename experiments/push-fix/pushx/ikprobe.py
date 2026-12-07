"""twin-push: where can the closed finger tips push low without the camera case leading? (kinematics only)"""
import sys,math,itertools;sys.path.insert(0,'harness');sys.path.insert(0,'.')
import numpy as np,kin
from geom import Model,GRIPPER,FLOOR_Z
from motion import Motion
import skills as S
m=Model();mo=Motion(None,m)
rest=m.arm.raw(np.array([0,kin.REST['2'],kin.REST['3'],kin.REST['4'],0]));rest['6']=2045
dvec=np.array([1.0,0,0]);TIP=np.array([0,0,-0.027])+[0.002,0.003,0]
for x in (0.10,0.13,0.16,0.19):
  for p in (-0.3,0.0,0.25,0.45,0.6,0.8,1.05,1.25,1.45):
    row=[]
    for dz in (0.025,0.03,0.035,0.04,0.05,0.06):
      g=np.array([x,0.0,FLOOR_Z+dz])
      try:r=mo.solve(g,p,raw=rest)
      except ValueError as e:row.append(str(e)[:6]);continue
      best=None
      for t in range(m.arm.rng['5'][0]+60,m.arm.rng['5'][1]-60,10):
        rr={**r,'5':t};pp,R=m.tcp(rr);W=pp+S.CASE@R.T;tip=pp+R@TIP
        lead=float((W@dvec).max()-tip@dvec)
        try:mo.solve(g,p,raw=rest,roll=t)
        except ValueError:continue
        if best is None or lead<best[0]:best=(lead,t,(tip[2]-FLOOR_Z),W[:,2].min()-FLOOR_Z)
      row.append(f'{best[0]*100:+5.1f}/{best[2]*100:3.1f}' if best else ' roll ')
    print(f'x={x:.2f} p={p:+.2f}',' | '.join(row))
