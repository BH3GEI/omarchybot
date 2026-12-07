"""Loopback stand-in for hardware.Hardware: same methods, no serial ports. Servos move toward their goal
at the commanded goal speed (ticks/s); wheels report the commanded speed. Used by flow-sim.yml and tests."""
import math,time
import kin,kinematics as K

REST={'A':{'1':2100,'2':1450,'3':3064,'4':1426,'5':2174,'6':2996},   # A folded rest (tests/test_kin.py)
      'B':{'1':2031,'2':1458,'3':3050,'4':1440,'5':2024,'6':2400}}

class FakeHardware:
    def __init__(self,bot='B',clock=time.monotonic,pos=None):
        self.bot=bot;self.clock=clock;self.rng={str(k):v for k,v in kin.CAL[bot].items()}
        self.pos={k:float(v) for k,v in (pos or REST[bot]).items()};self.goal=dict(self.pos);self.speed={k:3000 for k in self.pos}
        self.wheel={7:0,8:0,9:0};self.held=set();self.wheels=False;self.t=clock();self.log=[]
    def _advance(self):
        now=self.clock();dt=now-self.t;self.t=now
        for k in self.pos:
            if int(k) not in self.held:continue
            d=self.goal[k]-self.pos[k];step=self.speed[k]*dt
            self.pos[k]=self.goal[k] if abs(d)<=step else self.pos[k]+math.copysign(step,d)
    def positions(self):self._advance();return {k:int(round(v)) for k,v in self.pos.items()}
    def ranges(self):return {int(k):v for k,v in self.rng.items()}
    def validate_joints(self,targets):
        p=self.positions()
        for k,t in targets.items():
            lo,hi=self.rng[str(k)]
            if not lo<=t<=hi or abs(t-p[str(k)])>400:raise ValueError('joint limit/step exceeded: '+str(k))
    def joints(self,targets,speeds=None):
        self._advance();self.log.append(('joints',dict(targets),dict(speeds or {})))
        for i in range(1,7):
            if i not in self.held:self.goal[str(i)]=self.pos[str(i)]   # first enable aligns; held joints keep their goal
            self.held.add(i)
        for k in self.speed:self.speed[k]=3000
        for k,v in (speeds or {}).items():
            if int(k)!=6:self.speed[str(k)]=max(1,min(int(v),3000))
        for k,p in targets.items():self.goal[str(k)]=float(p)
    def velocity(self,v):
        self.wheels=True;self.log.append(('velocity',list(v)))
        self.wheel={i:int(r) for i,r in K.wheel_tick_rates(*v,[7,8,9]).items()}
    def stream(self,targets,speeds):
        self._advance()
        for k,v in speeds.items():
            if int(k)!=6:self.speed[str(k)]=max(1,min(int(v),3000))
        for k,p in targets.items():self.goal[str(k)]=float(p)
    def release(self,ids):
        for i in ids:self.held.discard(int(i))
    def stop(self,latch=True):
        self._advance();self.log.append(('stop',))
        self.wheel={7:0,8:0,9:0}
        for i in (self.held if latch else ()):self.goal[str(i)]=self.pos[str(i)]
    def reached(self,c):
        p=self.positions();return all(abs(p[str(k)]-v)<=20 for k,v in c['targets'].items())
    def state(self):
        p=self.positions()
        return {'grip':{'p0':32,'p':128,'torque_limit':1000},'joints':{k:{'pos':v,'torque':int(int(k) in self.held)} for k,v in p.items()},
                'wheel_speed':dict(self.wheel),'body_velocity':K.body_velocity_from_ticks(self.wheel),'time':time.time(),'fake':True}
    def close(self):self.stop()
