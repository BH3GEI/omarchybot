import sys;sys.path.insert(0,'harness');sys.path.insert(0,'.')
import numpy as np,kin
arm=kin.Arm(kin.CAL['B'],'B')
raw={str(i):int(arm.mid[str(i)]) for i in range(1,6)};raw.update({'1':2048,'2':1500,'3':2900,'4':2500,'5':2048,'6':2800})
for z in (-0.20,-0.19,-0.18,-0.17,-0.16):
    row=[]
    for pitch in (1.45,1.25,1.05,0.8,0.6):
        xs=[]
        for x in np.arange(0.12,0.42,0.01):
            try:arm.ik([x,-0.08,z],raw,pitch);xs.append(x)
            except ValueError:pass
        row.append(f'p{pitch}: {min(xs):.2f}-{max(xs):.2f}' if xs else f'p{pitch}: none')
    print('tcp z',z,' | '.join(row))
