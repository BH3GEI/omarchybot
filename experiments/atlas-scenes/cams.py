import numpy as np, math
def quat_from_R(R):
    m=R; t=np.trace(m)
    if t>0:
        s=math.sqrt(t+1)*2; w=.25*s; x=(m[2,1]-m[1,2])/s; y=(m[0,2]-m[2,0])/s; z=(m[1,0]-m[0,1])/s
    elif m[0,0]>m[1,1] and m[0,0]>m[2,2]:
        s=math.sqrt(1+m[0,0]-m[1,1]-m[2,2])*2; w=(m[2,1]-m[1,2])/s; x=.25*s; y=(m[0,1]+m[1,0])/s; z=(m[0,2]+m[2,0])/s
    elif m[1,1]>m[2,2]:
        s=math.sqrt(1+m[1,1]-m[0,0]-m[2,2])*2; w=(m[0,2]-m[2,0])/s; x=(m[0,1]+m[1,0])/s; y=.25*s; z=(m[1,2]+m[2,1])/s
    else:
        s=math.sqrt(1+m[2,2]-m[0,0]-m[1,1])*2; w=(m[1,0]-m[0,1])/s; x=(m[0,2]+m[2,0])/s; y=(m[1,2]+m[2,1])/s; z=.25*s
    return [float(x),float(y),float(z),float(w)]
def look_at(pos, target, worldup=(0,0,1)):
    pos=np.array(pos,float); target=np.array(target,float)
    d=target-pos; d/=np.linalg.norm(d)
    B=-d
    R_=np.cross(d, np.array(worldup,float))
    if np.linalg.norm(R_)<1e-6: R_=np.array([1.,0,0])
    R_/=np.linalg.norm(R_)
    U=np.cross(B,R_)
    M=np.stack([R_,U,B],1)
    return {"extrinsics":{"coordinateSystem":"rub","position":[float(v) for v in pos],"quaternion":quat_from_R(M)},
            "intrinsics":{"width":1280,"height":720,"fx":FX,"fy":FX,"cx":640,"cy":360}}
FX=1100.0
