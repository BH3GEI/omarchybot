"""SimEnv with the suite's limits and monitors. Limit exceptions derive from BaseException on purpose: the harness has
several `except Exception` blocks around skills, and a limit must end the episode, not become one more skill error."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in (ROOT/'harness',ROOT.parent/'sim',ROOT):
    if str(p) not in sys.path:sys.path.insert(0,str(p))
import evalsuite.scenes  # registers the suite scenes
from env import SimEnv
import rtime

class LimitHit(BaseException):
    def __init__(s,kind):super().__init__(kind);s.kind=kind

class SuiteEnv(SimEnv):
    def __init__(s,scene,seed,error,limits=None,watch_held=(),hard=None,**kw):
        """hard: suite v2 difficulty spec (evalsuite/hard.parse); None/level 0 = v1, untouched"""
        from evalsuite import hard as H,scenes
        if scene.startswith('gen_'):
            from evalsuite import gen;s.hard=gen.draw(scene,seed,hard)
        else:s.hard=H.draw(seed,hard) if hard else {}
        s._cam=None
        if s.hard and scene!='suite_valve' and not scene.startswith('gen_'):raise ValueError(f'difficulty axes are defined for valve_turn only (scene {scene})')
        scenes.HARD=dict(s.hard)
        if 'joint' in s.hard and error=='random':
            import kin;kw['delta']=H.delta(seed,s.hard,kin.Arm(kin.CAL['B'],'B').delta)
        try:super().__init__(scene,seed,error,**kw)
        finally:scenes.HARD={}
        if 'camera' in s.hard:s._cam=H.CamNoise(seed,s.hard['camera'])
        s.limits=limits or {};s.t_start=s.clock();s.cmds=0;s.hit=None
        s.hits=set();s.ever_held=set();s._n=0;s.watch_held=watch_held;s.trace=None   # evalsuite.trace (DORA_TRACE), set by the worker
        s.pen=None   # evalsuite.pen (DORA_PEN), set by the worker
        m=s.tw.m;s._root={}
        for g in range(m.ngeom):
            b=m.geom_bodyid[g]
            while m.body_parentid[b]!=0:b=m.body_parentid[b]
            s._root[g]=m.body(b).name
    def _low(s,g):return s.tw.m.geom(g).name.startswith('room_low')
    def _monitor(s):
        d=s.tw.d;R=s._root
        for c in d.contact[:d.ncon]:
            a,b=R[c.geom1],R[c.geom2]
            if a=='B' and b.startswith('obst'):s.hits.add(b)
            elif b=='B' and a.startswith('obst'):s.hits.add(a)
            elif (a=='B' and b=='room' and not s._low(c.geom2)) or (b=='B' and a=='room' and not s._low(c.geom1)):s.hits.add('room')
        s._n+=1
        if s.watch_held and s._n%5==0:
            for n in s.tw._gripper_contacts():
                if n in s.watch_held:s.ever_held.add(n)
    def tick(s,n=1):
      with rtime.sec('phys'):
        for _ in range(n):
            if s.hit:raise LimitHit(s.hit)
            if 'sim_s' in s.limits and s.clock()-s.t_start>s.limits['sim_s']:s.hit='timeout';raise LimitHit('timeout')
            if s.pen:
                import time;w=time.perf_counter();super().tick(1);s.pen.tick(time.perf_counter()-w,s.TICK_STEPS)
            else:super().tick(1)
            s._monitor()
            if s.trace:s.trace.tick()
    def send(s,c,timeout=8.0):
        s.cmds+=1
        if s.trace:s.trace.cmd(c)
        if 'cmds' in s.limits and s.cmds>s.limits['cmds']:
            s.hit='step_limit';raise LimitHit('step_limit')
        return super().send(c,timeout)
    def frame(s):
      with rtime.sec('render'):
        f=super().frame()
        f=s._cam(f,s.twin_mod.DEPTH_SCALE) if s._cam else f
        if s.trace:s.trace.img(f.rgb,'wrist')
        return f
