"""Frames shared by perception, skills and the world model.
base = arm base_link (x forward, z up, origin on the arm mounting plane); tcp = gripper_frame_link; cam = optical.
Everything here uses the PLANNING model (kin.Arm + the fitted wrist extrinsic), i.e. what the robot believes. The
true geometry differs (kinematic error); the harness copes by re-measuring from the wrist camera near the target."""
import json,math
import numpy as np
from scipy.spatial.transform import Rotation
from env import ROOT
import kin

_C=json.load(open(ROOT/'valve_calib.json'))
X_R=Rotation.from_rotvec(_C['rotvec']).as_matrix();X_t=np.array(_C['t']);DEPTH_SCALE=_C['depth_scale']
FLOOR_Z=-kin.FLOOR['B'][1]   # floor height in the base frame (level to 0.9 deg)

# Gripper: B's real jaws, measured from the wrist image (sim/jaw_tips.py: tip pixels on 84 real frames, back-projected
# at 7.2 cm with the calibrated extrinsic; the twin builds its fingers from the same numbers, sim/twin.real_jaws).
# Fingers point along tcp +z; the jaws close along tcp -y (the closing line between the two tips); the tips sit 2.7 cm
# behind the URDF TCP. GRASP = 1 cm in from the tips, between the finger pads (tcp frame). The real-robot grasp centre
# found independently in valve_run.G is (0, 0.003, -0.036).
# close_axis points from the fixed finger to the moving one. Only the moving finger opens (it swings ~67 deg about a
# pivot 8 cm behind its tip at open=2800), so the open hand is not centred on GRASP: the fixed pad's inner face stays
# fixed_gap (m) from GRASP along -close_axis (twin: pad centres at tcp y +12 / -6.4 mm, 12 mm thick, GRASP at y +3).
GRIPPER=dict(close_axis=np.array([-0.114,-0.993,0.0]),approach_axis=np.array([0,0,1.0]),grasp=np.array([0.002,0.003,-0.037]),
             open=2800,empty=2045,stall_margin=30,max_width=0.06,fixed_gap=0.003)

class Model:
    """planning model: kin.Arm (controller geometry) + extrinsic. delta can be replaced by the world model's estimate."""
    def __init__(s,arm=None,delta=None):
        s.arm=arm or kin.Arm(kin.CAL['B'],'B')
        if delta is not None:s.arm.delta=np.asarray(delta,float)
    def tcp(s,raw):
        p,R=s.arm.fk(raw);return np.asarray(p),np.asarray(R)
    def cam(s,raw):
        p,R=s.tcp(raw);return p+R@X_t,R@X_R
    def grasp_point(s,raw):
        p,R=s.tcp(raw);return p+R@GRIPPER['grasp']
    def to_base(s,Pc,raw):
        c,R=s.cam(raw);return c+(np.atleast_2d(Pc)*DEPTH_SCALE)@R.T
    def to_cam(s,Pb,raw):
        c,R=s.cam(raw);return ((np.atleast_2d(Pb)-c)@R)/DEPTH_SCALE
    def project(s,Pb,raw,intr):
        Pc=s.to_cam(Pb,raw);z=np.maximum(Pc[:,2],1e-6)
        return np.c_[intr['fx']*Pc[:,0]/z+intr['cx'],intr['fy']*Pc[:,1]/z+intr['cy']],Pc[:,2]

def backproject(depth,intr,step=2,mask=None):
    """-> camera-frame points (Orbbec metres), pixel coords (u,v)"""
    v,u=np.mgrid[0:depth.shape[0]:step,0:depth.shape[1]:step];z=depth[v,u].astype(float)/1000;m=z>0.1
    if mask is not None:m&=mask[v,u]
    u,v,z=u[m],v[m],z[m]
    return np.c_[(u-intr['cx'])*z/intr['fx'],(v-intr['cy'])*z/intr['fy'],z],np.c_[u,v]

def tool_frame(approach,close):
    """rotation whose z = approach direction (fingers), x = jaw closing axis (made orthogonal)"""
    z=np.asarray(approach,float);z/=np.linalg.norm(z);x=np.asarray(close,float)-z*(z@close);x/=np.linalg.norm(x)
    return np.c_[x,np.cross(z,x),z]
