"""Single-owner command state machine. No robot dependencies (kinematics injected); deterministic tests."""
import math,time,os,re
RESULTS_KEEP=20   # results carried in each state message (all are kept internally, 1000 per session)

class Controller:
    def __init__(self, hardware, clock=time.monotonic, arm=None):
        # arm: kin.Arm -> pose/IK + kinematic gate on joints/pose + posture (retract) rule; None = legacy
        self.hw=hardware; self.clock=clock; self.arm=arm; self.active=None; self.results={}; self.fault=None
        self.last_submit=self.clock(); self.ext_since=None; self.posture_t=0; self.posture=None; self.retracts=0; self.retract_after=None; self.lease_until=0.0
        # WetRobo-style demos (demo.py): streamed replay, kinesthetic teach, recording, live bias
        self.replay=None;self.traj_t0=0.0;self.traj_error=None;self.last_traj=None;self.last_cmd=None
        self.recorder=None;self.last_rec=None;self.bias=([0.0,0.0,0.0],0.0)
    def submit(self, c):
        ident=c.get('id')
        if not isinstance(ident,str) or not 1<=len(ident)<=80:raise ValueError('id required')
        if ident in self.results:return self.results[ident]
        kind=c.get('kind')
        if kind=='stop':
            self.lease_until=0.0;self.stop('cancelled');self.results[ident]={'status':'done'};return self.results[ident]
        if kind=='lease':
            # active task: total-extension cap (EXT_MAX_S) raised until now+seconds, bounded to LEASE_MAX after the
            # extension began. The HOLD_S idle rule is unchanged: the task must keep commanding.
            import kin
            sec=c.get('seconds')
            if type(sec) not in (int,float) or not math.isfinite(sec) or not 0<sec<=kin.LEASE_MAX:raise ValueError('lease seconds must be 0..%g'%kin.LEASE_MAX)
            now=self.clock();start=self.ext_since if self.ext_since is not None else now
            self.lease_until=min(now+sec,start+kin.LEASE_MAX)
            self.results[ident]={'status':'done','lease_s':round(self.lease_until-now,2)};return self.results[ident]
        if kind=='bias':return self._bias(c)
        if kind=='record':return self._record(c)
        if self.fault:raise ValueError('controller fault: '+self.fault)
        if self.active and self.active['kind']=='teach' and kind=='joints' and isinstance(c.get('targets'),dict) and set(map(str,c['targets']))=={'6'}:
            v=c['targets'].get('6',c['targets'].get(6));lo,hi=self.arm.rng['6']
            if type(v) is not int or not max(lo,2057)<=v<=hi:raise ValueError('gripper target out of range')
            self.hw.stream({'6':v},{});return self._done(c)   # gripper stays commandable while teaching
        if self.active:raise ValueError('busy')
        if kind in('traj','teach'):
            if len(self.results)>=1000:raise ValueError('session command limit')
            if self.clock()-c['_received']>0.5:raise ValueError('stale command')
            return self._traj(c) if kind=='traj' else self._teach(c)
        if len(self.results)>=1000:raise ValueError('session command limit')
        ttl=c.get('duration',0)
        if type(ttl) not in (int,float) or not math.isfinite(ttl) or not 0<ttl<=3:raise ValueError('duration must be 0..3 seconds')
        if self.clock()-c['_received']>0.5:raise ValueError('stale command')
        if kind=='velocity':
            v=c.get('velocity')
            if not isinstance(v,list) or len(v)!=3 or any(type(x) not in (int,float) or not math.isfinite(x) for x in v):raise ValueError('invalid velocity')
            if math.hypot(v[0],v[1])>0.1 or abs(v[2])>0.3:raise ValueError('velocity limit')
        elif kind in('joints','pose'):
            speeds=None
            if kind=='pose':
                xyz,pitch=c.get('xyz'),c.get('pitch')
                if not self.arm:raise ValueError('pose unsupported: no kinematics')
                if not isinstance(xyz,list) or len(xyz)!=3 or any(type(x) not in (int,float) or not math.isfinite(x) or abs(x)>1 for x in xyz):raise ValueError('invalid xyz')
                if pitch is not None and (type(pitch) not in (int,float) or not math.isfinite(pitch) or abs(pitch)>2):raise ValueError('invalid pitch')
                targets=self.arm.ik(xyz,raw:=self.hw.positions(),pitch)
                if not targets:raise ValueError('already at pose')
            else:
                targets=c.get('targets')
                if not isinstance(targets,dict) or not targets:raise ValueError('targets required')
                if any(str(k) not in {str(i) for i in range(1,7)} or type(v) is not int for k,v in targets.items()):raise ValueError('invalid joint target')
            self.hw.validate_joints(targets)
            if self.arm:speeds=self.arm.check(raw if kind=='pose' else self.hw.positions(),targets,ttl)
        else:raise ValueError('unknown kind')
        self.active=dict(c,deadline=self.clock()+ttl)
        if kind=='pose':self.active['targets']=targets
        self.results[ident]={'status':'running'}
        self.last_submit=self.clock()
        try:
            if kind=='velocity':self.hw.velocity(v)
            elif speeds:self.hw.joints(targets,{k:s for k,s in speeds.items() if k in targets})
            else:self.hw.joints(targets)
        except Exception as e:
            self.fault=str(e);self.stop('failed');raise
        return self.results[ident]
    def stop(self,status,latch=True):
        c=self.active
        try:self.hw.stop(latch=latch)
        except Exception as e:self.fault=str(e);status='failed'
        if c and c['kind']=='teach':   # re-hold: goal=present on every joint, then torque on (hardware.joints)
            try:self.hw.joints({})
            except Exception as e:self.fault=str(e);status='failed'
            if self.recorder:self.last_rec={'path':self.recorder.path,'samples':self.recorder.close()};self.recorder=None
            self.last_submit=self.clock()
        if c and c['kind']=='traj' and self.replay:
            self.last_traj=dict(self.replay.info(self.clock()-self.traj_t0),status=status,error=self.traj_error)
            self.replay=None;self.last_cmd=None;self.last_submit=self.clock()
        if c:
            self.results[c['id']]={'status':status}
            self.active=None
    def tick(self):
        if self.active and self.active['kind']=='traj':self.traj_tick()
        elif self.active and self.active['kind']=='teach':
            if self.clock()>=self.active['deadline']:self.stop('done')
        elif self.active and self.clock()>=self.active['deadline']:
            c=self.active
            try:
                ok=self.hw.reached(c) if c['kind']!='velocity' else True
                self.stop('done' if ok else 'failed',latch=False)   # deadline: arm keeps its goal (see Hardware.stop)
            except Exception as e:
                self.fault=str(e);self.stop('failed')
        self.record_tick()
        self.posture_tick()
    def posture_tick(self):
        """Owner rule: lift/elbow must not stay extended. Extended (kin.R_EXT) for HOLD_S since the later of
        extension/last command, or EXT_MAX_S in total -> fold to rest (pan/roll/gripper kept)."""
        now=self.clock()
        if not self.arm or self.active or self.fault or now-self.posture_t<0.5:return
        import kin
        self.posture_t=now
        try:raw=self.hw.positions()
        except Exception as e:self.fault=str(e);return
        if self.arm.reach(self.arm.q(raw))<=kin.R_EXT:self.ext_since=None;self.posture=None;return  # lease (if any) stays until it expires
        if self.ext_since is None:
            self.ext_since=now
            if self.lease_until>now:self.lease_until=min(self.lease_until,now+kin.LEASE_MAX)
        if not getattr(self.hw,'held',True):return  # arm not under our torque: never grab it
        if now-max(self.ext_since,self.last_submit)<kin.HOLD_S and (now-self.ext_since<kin.EXT_MAX_S or now<self.lease_until):return
        self.lease_until=0.0
        last='retract-%d'%self.retracts
        if self.results.get(last,{}).get('status') in('failed','cancelled') and self.retract_after==self.last_submit:
            self.posture=last+' did not finish; no retry until a new command';return
        try:targets,t,speeds=self.arm.retract(raw)
        except ValueError as e:self.posture='retract blocked: '+str(e);return
        self.retracts+=1;self.retract_after=self.last_submit;ident='retract-%d'%self.retracts
        self.active={'id':ident,'kind':'retract','targets':targets,'deadline':now+t};self.results[ident]={'status':'running'}
        try:self.hw.joints(targets,speeds)
        except Exception as e:self.fault=str(e);self.stop('failed')
    def snapshot(self):
        tr=self.replay.info(self.clock()-self.traj_t0) if self.replay else self.last_traj
        rec={'path':self.recorder.path,'samples':self.recorder.n} if self.recorder else self.last_rec
        keep=list(self.results)[-RESULTS_KEEP:]+([self.active['id']] if self.active else [])   # state is published ~30 Hz: recent only
        return {'active':self.active,'results':{k:self.results[k] for k in keep if k in self.results},'results_n':len(self.results),'fault':self.fault,'posture':self.posture,'lease_s':round(max(0.0,self.lease_until-self.clock()),1),
                'traj':tr,'bias':{'xyz':self.bias[0],'yaw':self.bias[1]},'recording':rec,'recording_on':bool(self.recorder)}
    # ---------------------------------------------------------------- demos: traj / teach / record / bias
    demo_dir='demos'
    def _done(self,c,**kw):self.results[c['id']]={'status':'done',**kw};return self.results[c['id']]
    def _demo_path(self,name):
        if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]{0,59}',name):raise ValueError('demo name must match [A-Za-z0-9_.-]{1,60}')
        os.makedirs(self.demo_dir,exist_ok=True);return os.path.join(self.demo_dir,name+'.jsonl')
    def _bias(self,c):
        import demo
        xyz,yaw=([0,0,0],0.0) if c.get('reset') else (c.get('xyz',[0,0,0]),c.get('yaw',0.0))
        if not isinstance(xyz,list) or len(xyz)!=3 or any(type(x) not in(int,float) for x in xyz) or type(yaw) not in(int,float):raise ValueError('bias: xyz [3 numbers] m, yaw rad')
        b,y=demo.clamp_bias(xyz,yaw);self.bias=([round(float(x),4) for x in b],round(y,4))
        if self.replay:self.replay.set_bias(*self.bias)
        return self._done(c,bias=self.bias[0],yaw=self.bias[1])
    def _base(self):
        a=self.active;return a['velocity'] if a and a['kind']=='velocity' else [0,0,0]
    def _record(self,c):
        import demo
        a=c.get('action')
        if a=='start':
            if not self.arm:raise ValueError('record needs kinematics')
            if self.recorder:raise ValueError('already recording '+self.recorder.path)
            meta=c.get('meta') or {}
            if not isinstance(meta,dict):raise ValueError('meta must be an object')
            self.recorder=demo.Recorder(self._demo_path(c.get('name')),demo.header(c['name'],self.arm.bot,c.get('source','record'),self.arm.rng,meta),self.arm,self.clock)
            self.recorder.add(self.hw.positions(),self._base());return self._done(c,path=self.recorder.path)
        if a=='stop':
            if not self.recorder:raise ValueError('not recording')
            if self.active and self.active['kind']=='teach':raise ValueError('teach in progress: send stop to end it')
            r=self.recorder;self.recorder=None;self.last_rec={'path':r.path,'samples':r.close()};return self._done(c,**self.last_rec)
        raise ValueError('record action must be start|stop')
    def record_tick(self):
        if self.recorder and self.recorder.due():
            try:self.recorder.add(self.hw.positions(),self._base())
            except Exception as e:self.fault=str(e);self.stop('failed')
    def _traj(self,c):
        import demo
        if not self.arm:raise ValueError('traj needs kinematics')
        sp=c.get('speed',0.5)
        if type(sp) not in(int,float) or not math.isfinite(sp):raise ValueError('speed must be a number')
        head,samples=demo.load(self._demo_path(c.get('demo')))
        if head.get('bot') and self.arm.bot and head['bot']!=self.arm.bot and not c.get('any_bot'):
            raise ValueError(f"demo recorded on {head['bot']}, this is {self.arm.bot} (raw ticks differ; pass any_bot to force)")
        raw=self.hw.positions();self.hw.validate_joints({k:raw[k] for k in '123456'})   # temperatures + EEPROM range
        rp=demo.Replay(self.arm,head,samples,raw,float(sp),self.bias)   # validates every nominal setpoint
        self.hw.joints({})   # hold: goal=present on all joints, torque on
        now=self.clock();self.replay=rp;self.traj_t0=now;self.traj_error=None;self.last_cmd=None
        self.active={'id':c['id'],'kind':'traj','demo':head['name'],'deadline':now+rp.T+1.0}
        self.results[c['id']]={'status':'running'};self.last_submit=now
        return self.results[c['id']]
    def traj_tick(self):
        import demo
        rp=self.replay;t=self.clock()-self.traj_t0
        if rp.t_last is not None and t-rp.t_last<0.015:return   # tick() runs twice per event
        try:
            pos=self.hw.positions()
            if self.last_cmd:
                err=max(abs(pos[k]-self.last_cmd[k]) for k in '12345')
                if err>demo.TRACK_MAX:raise ValueError(f'tracking error {err} ticks (stall/obstacle)')
            if rp.done(t):
                if t>=rp.T+0.3:self.stop('done')
                return
            raw,speeds=rp.step(t,pos);self.hw.stream(raw,speeds);self.last_cmd=raw
        except ValueError as e:self.traj_error=str(e);self.stop('failed')   # reject -> hold
        except Exception as e:self.fault=str(e);self.traj_error=str(e);self.stop('failed')
    def _teach(self,c):
        import demo
        if not self.arm:raise ValueError('teach needs kinematics')
        sec=c.get('seconds',20)
        if type(sec) not in(int,float) or not 1<=sec<=60:raise ValueError('teach seconds must be 1..60')
        if self.recorder:raise ValueError('already recording '+self.recorder.path)
        path=self._demo_path(c.get('name'));meta=c.get('meta') or {}
        if not isinstance(meta,dict):raise ValueError('meta must be an object')
        self.hw.joints({})
        self.recorder=demo.Recorder(path,demo.header(c['name'],self.arm.bot,'teach',self.arm.rng,meta),self.arm,self.clock)
        self.recorder.add(self.hw.positions())
        self.hw.release([1,2,3,4,5])   # owner moves the arm by hand; gripper stays held + commandable
        now=self.clock();self.active={'id':c['id'],'kind':'teach','name':c['name'],'deadline':now+sec}
        self.results[c['id']]={'status':'running'};self.last_submit=now
        return self.results[c['id']]
