import sys,fcntl,os,subprocess,time
from contextlib import ExitStack
sys.path.insert(0,'/home/HwHiAiUser/calibrate-so101')
import test_chassis_and_arm as T
import kinematics as K

class Hardware:
    def __init__(self, arm, base):
        self.stack=ExitStack();self.arm=None;self.base=None;self.held=set();self.wheels=False
        try:
            for port in [arm,base]:
                lock=self.stack.enter_context(open('/tmp/dora-control-'+os.path.basename(os.path.realpath(port))+'.lock','w'))
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                r=subprocess.run(['fuser',port],capture_output=True)
                if r.returncode==0:raise RuntimeError('serial port occupied: '+port)
            self.arm=self.stack.enter_context(T.ServoBus(arm))
            self.base=self.stack.enter_context(T.ServoBus(base))
        except BaseException:self.stack.close();raise
        # gripper squeeze: STS P-coef (21) x4, goal speed (46) 0=max, torque limit (48) full; lock stays on -> RAM-only, reverts on power cycle
        self.grip_p0=self.arm.read1(6,21);self.grip_p=min(250,self.grip_p0*4)
        self.grip_tl=self.arm.read2(6,48)
    def validate_joints(self,targets):
        for k,target in targets.items():
            i=int(k);p=self.arm.read2(i,T.ADDR_PRESENT_POS)
            lo=self.arm.read2(i,T.ADDR_MIN_LIMIT);hi=self.arm.read2(i,T.ADDR_MAX_LIMIT)
            if not 0<=lo<hi<=4095 or not lo<=target<=hi or abs(target-p)>400:raise ValueError('joint limit/step exceeded: '+k)
            temp=self.arm.read1(i,T.ADDR_PRESENT_TEMP)
            if not 0<temp<65:raise ValueError('temperature invalid/high: '+k)
    def positions(self):return {str(i):self.arm.read2(i,T.ADDR_PRESENT_POS) for i in range(1,7)}
    def ranges(self):return {i:(self.arm.read2(i,T.ADDR_MIN_LIMIT),self.arm.read2(i,T.ADDR_MAX_LIMIT)) for i in range(1,7)}
    def joints(self,targets,speeds=None):
        # Align goals to the present position only for joints not yet under our torque (first enable). Held joints keep
        # their goal: re-latching present position on every command let gravity sag ratchet (shoulder sank ~145 ticks
        # over a few gripper commands with the arm extended).
        for i in range(1,7):
            if i in self.held:continue
            p=self.arm.read2(i,T.ADDR_PRESENT_POS)
            self.arm.write2(i,T.ADDR_GOAL_POS,p)
        for i in range(1,7):
            self.arm.write1(i,T.ADDR_ACC,0 if i==6 else 10)
            if i==6:self.arm.write1(6,21,self.grip_p);self.arm.write2(6,46,0);self.arm.write2(6,48,1000)  # gripper: no ramp, full speed/torque
            self.arm.write1(i,T.ADDR_TORQUE,1);self.held.add(i)
        # per-joint goal speed (46, ticks/s, >=1: 0 means max) from kin.check: joints arrive together, <= speed cap
        for k,v in (speeds or {}).items():
            if int(k)!=6:self.arm.write2(int(k),46,max(1,min(int(v),3000)))
        for k,p in targets.items():self.arm.write2(int(k),T.ADDR_GOAL_POS,p)
    def stream(self,targets,speeds):
        # streamed setpoint (demo replay, ~30-50 Hz): torque already on (joints({}) first); goal speed + goal only
        for k,v in speeds.items():
            if int(k)!=6:self.arm.write2(int(k),46,max(1,min(int(v),3000)))
        for k,p in targets.items():self.arm.write2(int(k),T.ADDR_GOAL_POS,int(p))
    def release(self,ids):
        # kinesthetic teach: torque off on these joints (owner holds the arm). Re-hold with joints({}): goal=present first
        for i in ids:self.arm.write1(int(i),T.ADDR_TORQUE,0);self.held.discard(int(i))
    def velocity(self,v):
        if not self.wheels:
            self.wheels=True
            for i in [7,8,9]:
                self.base.write2(i,46,0)
                self.base.write1(i,55,0);self.base.write1(i,33,1);self.base.write1(i,55,1)
                self.base.write1(i,T.ADDR_TORQUE,1)
        for i,r in K.wheel_tick_rates(*v,[7,8,9]).items():self.base.write2(i,46,K.encode_speed(r))
    def stop(self,latch=True):
        """wheels to zero; latch=True (cancel/fault) also freezes held arm joints where they are. A command that simply
        reached its deadline passes latch=False so the arm keeps its commanded goal (no sag ratchet)."""
        errors=[]
        if self.wheels:
            for i in [7,8,9]:
                try:self.base.write2(i,46,0)
                except Exception as e:errors.append(str(e))
        for i in (self.held if latch else ()):
            try:self.arm.write2(i,T.ADDR_GOAL_POS,self.arm.read2(i,T.ADDR_PRESENT_POS))
            except Exception as e:errors.append(str(e))
        if errors:raise RuntimeError('; '.join(errors))
    def reached(self,c):
        return all(abs(self.arm.read2(int(k),T.ADDR_PRESENT_POS)-p)<=20 for k,p in c['targets'].items())
    def state(self):
        joints={str(i):{'pos':self.arm.read2(i,T.ADDR_PRESENT_POS),'torque':self.arm.read1(i,T.ADDR_TORQUE)} for i in range(1,7)}
        wheels={i:K.decode_speed(self.base.read2(i,58)) for i in [7,8,9]}
        return {'grip':{'p0':self.grip_p0,'p':self.arm.read1(6,21),'torque_limit':self.grip_tl},'joints':joints,'wheel_speed':wheels,'body_velocity':K.body_velocity_from_ticks(wheels),'time':time.time()}
    def close(self):
        try:self.stop()
        finally:self.stack.close()
