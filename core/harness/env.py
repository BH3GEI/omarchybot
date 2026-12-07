"""Robot environments behind one interface, so the same harness code drives the twin, the world-model rollouts
and (later) the real bot.

    env.send(cmd)   -> 'done' | 'failed'     one gateway command {kind: joints|pose|velocity|lease|stop, ...}; waits
                                             for its result. Raises Rejected if the controller's gate refuses it.
    env.raw()       -> {'1'..'6': ticks}      present joint positions
    env.frame()     -> Frame                  wrist RGB-D (+ the joints at capture)
    env.wait(s)     advance time (sim) / sleep (real)
    env.clock()     seconds

SimEnv runs the twin IN-PROCESS on simulated time (no HTTP, no wall-clock coupling): the real core.Controller and kin
gate tick at 50 Hz between physics steps, exactly as sim/server.py does, but as fast as the CPU allows. truth() is for
the evaluator only; the harness never reads it.
HttpEnv talks to a gateway (the twin server or, on the robot, 127.0.0.1:8877) and reads RGB-D from /rgbd (twin) or
the Orbbec (on B, via valve_bot.Cam)."""
import sys,json,time,uuid,io,argparse,urllib.request
from dataclasses import dataclass,field
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT.parent/'sim')]
import rtime

class Rejected(RuntimeError):pass

@dataclass
class Frame:
    rgb:np.ndarray            # HxWx3 uint8 RGB
    depth:np.ndarray          # HxW uint16 mm, Orbbec convention (true metres = mm/1000*depth_scale), 0 = invalid
    intr:dict                 # fx fy cx cy w h
    raw:dict                  # joint ticks at capture
    t:float=0.0
    meta:dict=field(default_factory=dict)

class SimEnv:
    TICK_STEPS=10   # physics steps (2 ms) per controller tick = 50 Hz
    def __init__(s,scene='valve',seed=0,error='random',xml=None,delta=None,render=True,raw0=None):
        import server,twin
        s.twin_mod=twin
        s.tw=server.Twin(scene,seed,error,xml=xml,delta=delta,render=render)
        s.hw=server.SimHardware(s.tw)
        import kin
        from core import Controller
        s.ctl=Controller(s.hw,clock=s.tw.clock,arm=kin.Arm(s.hw.ranges(),'B'))
        s.ctl.demo_dir=str(ROOT.parent/'sim'/'out'/'demos')
        if raw0:s.set_raw(raw0)
        s.log=[]
    def set_raw(s,raw):
        """teleport the arm to raw joint ticks (world-model rollouts start from the robot's present state)"""
        import mujoco
        for k,v in raw.items():
            sv=s.tw.servo[k];sv.goal=sv.sp=float(v);sv.v=0.0;s.tw.d.qpos[s.tw.qadr[int(k)-1]]=s.tw.raw2q(k,v)
            s.tw.d.ctrl[s.tw.aid[int(k)-1]]=s.tw.raw2q(k,v)
        s.tw.d.qvel[:]=0;mujoco.mj_forward(s.tw.m,s.tw.d);s.hw.held=set(range(1,7))
    def clock(s):return s.tw.d.time
    def tick(s,n=1):
        with rtime.sec('phys'):
            for _ in range(n):s.ctl.tick();s.tw.step(s.TICK_STEPS)
    def wait(s,sec):s.tick(max(1,int(round(sec/(s.TICK_STEPS*s.tw.m.opt.timestep)))))
    def send(s,c,timeout=8.0):
        c=dict(c,id=uuid.uuid4().hex,_received=s.clock())
        try:r=s.ctl.submit(c)
        except ValueError as e:
            a=s.ctl.active
            if str(e)=='busy' and a and a['kind']=='retract':
                # the controller's own posture rule (arm extended too long) folded the arm; nobody ticks the clock while
                # a command is rejected, so wait it out in sim time (bounded), then resubmit once
                t1=s.clock()
                while s.ctl.active and s.clock()-t1<10.0:s.tick()
                c=dict(c,_received=s.clock())
                try:r=s.ctl.submit(c)
                except ValueError as e2:raise Rejected(str(e2))
            else:raise Rejected(str(e)+(f" [active {a['kind']} deadline {a['deadline']:.2f} now {s.clock():.2f}]" if a else ''))
        t0=s.clock()
        while r['status']=='running':
            s.tick();r=s.ctl.results[c['id']]
            if s.clock()-t0>timeout:raise TimeoutError(c['kind'])
        s.log.append((round(s.clock(),2),c['kind'],r['status']))
        return r['status']
    def raw(s):return s.hw.positions()
    def frame(s):
        with rtime.sec('render'):return s._frame()
    def _frame(s):
        rgb,D,raw=s.tw.images('wrist',True);tw=s.twin_mod
        mm=np.where(D>=0.12,np.round(D/tw.DEPTH_SCALE*1000),0).astype(np.uint16)
        return Frame(rgb,mm,dict(tw.INTR),raw,s.clock())
    def view(s):return s.tw.images('orbit')[0]
    def truth(s):return s.tw.truth()

class HttpEnv:
    """gateway over HTTP: the twin server (DORA_SIM) or the bot's loopback gateway when running on the robot"""
    def __init__(s,url='http://127.0.0.1:8877',camera=None):
        s.u=url.rstrip('/');s.cam=camera;s.log=[]
    def _get(s,path='/',payload=None,timeout=5):
        r=urllib.request.urlopen(urllib.request.Request(s.u+path,data=json.dumps(payload).encode() if payload else None,headers={'Content-Type':'application/json'}),timeout=timeout)
        return r.read()
    def state(s):return json.loads(s._get())
    def clock(s):return time.monotonic()
    def wait(s,sec):time.sleep(sec)
    def send(s,c,timeout=8.0):
        c=dict(c,id=uuid.uuid4().hex);s._get('/',c);t0=time.monotonic()
        while True:
            st=s.state();r=st['results'].get(c['id']);l=st.get('last_command') or {}
            if l.get('id')==c['id'] and l.get('status')=='rejected':raise Rejected(l['error'])
            if r and r['status']!='running':s.log.append((round(time.time(),2),c['kind'],r['status']));return r['status']
            if time.monotonic()-t0>timeout:raise TimeoutError(c['kind'])
            time.sleep(0.02)
    def raw(s):return {k:v['pos'] for k,v in s.state()['hardware']['joints'].items()}
    def frame(s):
        if s.cam:   # on the robot: valve_bot.Cam (Orbbec) returns BGR
            img,D,i,r=s.cam.read();return Frame(img[...,::-1].copy(),D,dict(i,w=D.shape[1],h=D.shape[0]),r,time.time())
        z=np.load(io.BytesIO(s._get('/rgbd',timeout=20)))
        i=json.loads(str(z['intrinsics']));return Frame(z['rgb'],z['depth'],i,json.loads(str(z['joints'])),time.time())
    def truth(s):return json.loads(s._get('/sim/truth'))
