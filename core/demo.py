"""WetRobo-style demonstrations: one demo -> replay through the safety path -> live bias from perception.
Pure (numpy + kin); no robot I/O. Used by core.Controller (on the robot) and bot.py (on the Mac).

Format `dora-demo/1` (JSONL, one object per line; see skills/README.md):
  line 1  header {"format","name","bot","source": teach|record|events,"rate","created","ranges": EEPROM ranges,
                  "meta": free task data (e.g. valve pose in the arm base frame, base approach)}
  line 2+ sample {"t": s from start, "raw": [6 servo ticks, ids 1..6], "tcp": [x,y,z] m (arm base frame, FK),
                  "pitch": rad, "grip": raw gripper ticks, "base": [vx,vy,wz] commanded/measured body velocity}

Replay = approach (min-jerk in joint space from the current pose to the demo's first frame, <= APPROACH_QD) then
the demo resampled on the control clock, time-scaled by `speed` (<=1, and slowed further if a joint would exceed
0.9*kin.QD_MAX). Every setpoint passes Gate: joint limits, per-step cap and workspace box DERIVED FROM THE DEMO
(WetRobo: cap ~33% above the largest demonstrated step), kin speed cap, kin floor/deck keep-out; reject -> hold.
Bias: xyz (m, arm base frame) applied to the demo's TCP path by a per-step Newton IK that keeps the demo's tool
pitch; optional yaw (rad) about the pan axis = added to joint 1. Magnitude-capped, ramped at BIAS_RATE."""
import json,math,time
import numpy as np
import kin

FORMAT='dora-demo/1'
RATE=30.0          # Hz: recording and nominal control rate
MAX_BIAS=0.05      # m, |xyz bias| cap (WetRobo: largest hand bias 0.03, cap 0.06)
MAX_YAW=0.2        # rad, yaw bias cap
BIAS_RATE=0.05     # m/s: the effective bias ramps toward the set bias (a live change never jumps the arm)
YAW_RATE=0.3       # rad/s
STEP_MARGIN=1.33   # derived per-step cap = 1.33 x largest demo step (+ bias ramp)
BOX_MARGIN=0.02    # m, workspace box = demo TCP AABB grown by MAX_BIAS + this
APPROACH_QD=0.5    # rad/s peak joint speed of the approach to the first frame
MAX_TRAJ_S=kin.EXT_MAX_S  # a replay never runs longer than the posture rule's total-extension cap
TRACK_MAX=200      # ticks: commanded vs present beyond this -> stall/obstacle -> hold
KI=1.5             # 1/s: residual correction on the gravity joints 2-4 (servo P-sag; WetRobo 'measure the residual, command again')
I_MAX=60           # ticks, clamp of that correction (well inside TRACK_MAX)
SMOOTH=5           # taps of the centered moving average on joints 1-5 (hand jitter, 5 Hz event logs)

# ------------------------------------------------------------------ recording
def sample(t,raw,arm,base=None):
    r={str(k):int(v) for k,v in raw.items()};p,R=arm.fk(r)
    return {'t':round(float(t),4),'raw':[r[str(i)] for i in range(1,7)],'tcp':[round(float(x),4) for x in p],
            'pitch':round(math.asin(max(-1,min(1,-R[2,2]))),4),'grip':r['6'],'base':[round(float(x),4) for x in (base or (0,0,0))]}
def header(name,bot,source,ranges,meta=None,rate=RATE):
    return {'format':FORMAT,'name':name,'bot':bot,'source':source,'rate':rate,'created':time.strftime('%Y-%m-%dT%H:%M:%S'),
            'ranges':{str(k):list(v) for k,v in ranges.items()},'meta':meta or {}}
class Recorder:
    """Appends samples at <= RATE to a JSONL file (header first). add() is cheap; the caller supplies positions."""
    def __init__(self,path,head,arm,clock=time.monotonic):
        self.path=path;self.arm=arm;self.clock=clock;self.t0=None;self.next=self.last=-1;self.n=0
        self.f=open(path,'w');self.f.write(json.dumps(head)+'\n')
    def due(self):return self.t0 is None or self.clock()>=self.next-1e-3
    def add(self,raw,base=None):
        """on a fixed 1/RATE grid (a 20 ms tick still averages RATE); timestamps are the real read times"""
        now=self.clock()
        if self.t0 is None:self.t0=self.next=now
        elif now<self.next-1e-3:return False
        self.next=max(self.next+1/RATE,now);self.last=now;self.f.write(json.dumps(sample(now-self.t0,raw,self.arm,base))+'\n');self.n+=1;return True
    def close(self):
        if self.f:self.f.close();self.f=None
        return self.n
def save(path,head,samples):
    with open(path,'w') as f:
        f.write(json.dumps(head)+'\n')
        for s in samples:f.write(json.dumps(s)+'\n')
def load(path):
    with open(path) as f:lines=[json.loads(x) for x in f if x.strip()]
    if not lines or lines[0].get('format')!=FORMAT:raise ValueError(f'{path}: not a {FORMAT} file')
    if len(lines)<3:raise ValueError(f'{path}: needs >= 2 samples')
    return lines[0],lines[1:]
def from_events(rows,arm,t0=None,t1=None):
    """Samples from a controller events.jsonl (the 5 Hz state log every flow writes): turns any past
    agent-driven/controller-executed run into a demo after the fact. t0/t1: unix-time window."""
    out=[]
    for v in rows:
        h=v.get('hardware') or {};t=h.get('time')
        if t is None or (t0 and t<t0) or (t1 and t>t1):continue
        raw={k:j['pos'] for k,j in h['joints'].items()}
        if out and t<=out[-1]['_u']:continue
        s=sample(0,raw,arm,h.get('body_velocity'));s['_u']=t;out.append(s)
    for s in out:s['t']=round(s['_u']-out[0]['_u'],4)
    for s in out:s.pop('_u')
    return out

# ------------------------------------------------------------------ derived limits (WetRobo safety.py / cone_e clamp)
def resample(samples,rate=RATE,smooth=SMOOTH):
    """(t, raw float array N x 6) on a uniform grid; joints 1-5 smoothed (gripper events kept sharp)"""
    t=np.array([s['t'] for s in samples],float);R=np.array([s['raw'] for s in samples],float)
    if np.any(np.diff(t)<=0):raise ValueError('timestamps must increase')
    g=np.arange(0,t[-1]+1e-9,1/rate)
    if g[-1]<t[-1]-1e-6:g=np.append(g,t[-1])
    out=np.stack([np.interp(g,t,R[:,j]) for j in range(6)],1)
    if smooth>1 and len(g)>smooth:
        k=smooth//2;pad=np.pad(out[:,:5],((k,k),(0,0)),mode='edge');ker=np.ones(smooth)/smooth
        out[:,:5]=np.stack([np.convolve(pad[:,j],ker,'valid') for j in range(5)],1)
    return g,out
def limits(arm,samples):
    """per-step caps + workspace box from the demo itself"""
    g,R=resample(samples);Q=np.array([arm.q(_d(r)) for r in R]);P=np.array([_tcp(arm,q) for q in Q])
    step_m=float(np.max(np.linalg.norm(np.diff(P,axis=0),axis=1))) if len(P)>1 else 0.0
    step_t=float(np.max(np.abs(np.diff(R[:,:5],axis=0)))) if len(R)>1 else 0.0
    grow=MAX_BIAS+BOX_MARGIN
    return {'max_step_m':round(max(0.004,STEP_MARGIN*step_m+BIAS_RATE/RATE),4),
            'max_step_ticks':int(max(6,math.ceil(STEP_MARGIN*step_t)+6)),
            'box_lo':(P.min(0)-grow).round(3).tolist(),'box_hi':(P.max(0)+grow).round(3).tolist(),
            'demo_max_step_m':round(step_m,4),'demo_max_step_ticks':round(step_t,1),'duration':round(float(g[-1]),2)}
def _d(r):return {str(i+1):float(r[i]) for i in range(len(r))}
def _tcp(arm,q):return kin.CHAIN.forward(np.asarray(q,float)+arm.delta)[0]
def _pitch(arm,q):R=kin.CHAIN.forward(np.asarray(q,float)+arm.delta)[1];return math.asin(max(-1,min(1,-R[2,2])))

# ------------------------------------------------------------------ bias
def clamp_bias(xyz=(0,0,0),yaw=0.0):
    b=np.array([float(x) for x in xyz],float)
    if b.shape!=(3,) or not np.all(np.isfinite(b)) or not math.isfinite(yaw):raise ValueError('bias must be 3 finite numbers + yaw')
    n=np.linalg.norm(b)
    if n>MAX_BIAS:b=b*MAX_BIAS/n
    return b,float(max(-MAX_YAW,min(MAX_YAW,yaw)))
def ramp(cur,target,dt,rate):
    d=np.asarray(target,float)-np.asarray(cur,float);n=float(np.linalg.norm(d));m=rate*dt
    return np.asarray(target,float) if n<=m else np.asarray(cur,float)+d*m/n
def biased(arm,q_ref,b,dq0=None,iters=3):
    """joints 1-4 correction dq so TCP(q_ref+dq) = TCP(q_ref)+b with the demo's tool pitch; returns (q, dq).
    Warm-started from the previous step's dq. Raises if the residual stays > 3 mm."""
    q_ref=np.asarray(q_ref,float)
    if not np.any(b):return q_ref.copy(),np.zeros(5)
    x=_tcp(arm,q_ref)+b;pt=_pitch(arm,q_ref);dq=np.zeros(5) if dq0 is None else np.array(dq0,float)
    def err(dq):q=q_ref+dq;return np.append(x-_tcp(arm,q),0.1*(pt-_pitch(arm,q)))
    e=err(dq)
    for _ in range(iters):
        if np.linalg.norm(e[:3])<2e-4:break
        J=np.empty((4,4))
        for j in range(4):
            d=dq.copy();d[j]+=1e-5;J[:,j]=(e-err(d))/1e-5
        dq[:4]+=J.T@np.linalg.solve(J@J.T+1e-6*np.eye(4),e);e=err(dq)
    if np.linalg.norm(e[:3])>0.003:raise ValueError(f'bias IK residual {np.linalg.norm(e[:3])*1000:.1f} mm at bias {np.round(b,3).tolist()}')
    return q_ref+dq,dq

# ------------------------------------------------------------------ safety gate
class Gate:
    """Vets every streamed setpoint. Joint limits (never further out), derived per-step caps (scaled by the real
    step time), kin speed cap, derived workspace box (never further out), kin floor/deck keep-out (never further
    out). Raises ValueError -> the caller holds. Returns goal speeds (ticks/s) for joints 1-5."""
    def __init__(self,arm,lim):
        self.arm=arm;self.lim=lim;self.lo=np.array(lim['box_lo']);self.hi=np.array(lim['box_hi']);self.prev=None
    def reset(self,raw):q=self.arm.q(raw);self.prev=(dict(raw),q,_tcp(self.arm,q),self._box(q),self.arm._viol(q))
    def _box(self,q):p=_tcp(self.arm,q);return float(np.sum(np.maximum(0,self.lo-p)+np.maximum(0,p-self.hi)))
    def check(self,raw,dt):
        r0,q0,p0,b0,v0=self.prev;q=self.arm.q(raw);dt=max(dt,1/RATE);k=min(dt*RATE,6.0)
        out=lambda q:np.maximum(0,np.maximum(kin.Q_MIN-q,q-kin.Q_MAX))
        o0,o1=out(q0),out(q)
        for i in range(5):
            if o1[i]>o0[i]+1e-9:raise ValueError(f'joint {i+1} limit: {q[i]:.3f} rad')
        lo,hi=self.arm.rng['6']
        if not lo<=raw['6']<=hi or raw['6']<2057:raise ValueError(f"gripper {raw['6']} outside [{max(lo,2057)},{hi}]")
        d={k_:abs(raw[k_]-r0[k_]) for k_ in '12345'}
        if max(d.values())>self.lim['max_step_ticks']*k:raise ValueError(f"step {max(d.values()):.0f} ticks > cap {self.lim['max_step_ticks']}x{k:.1f}")
        if float(np.max(np.abs(q-q0)))/dt>kin.QD_MAX*1.05:raise ValueError(f'joint speed {float(np.max(np.abs(q-q0)))/dt:.2f} rad/s > {kin.QD_MAX}')
        p=_tcp(self.arm,q);sm=float(np.linalg.norm(p-p0))
        if sm>self.lim['max_step_m']*k:raise ValueError(f"TCP step {sm*1000:.1f} mm > cap {self.lim['max_step_m']*1000:.1f}x{k:.1f}")
        b=self._box(q)
        if b>max(b0,0)+1e-9:raise ValueError(f'TCP {np.round(p,3).tolist()} outside demo workspace box {self.lo.tolist()}..{self.hi.tolist()}')
        v=self.arm._viol(q)
        if v>max(v0,0)+1e-9:raise ValueError(f'floor/deck keep-out at TCP {np.round(p,3).tolist()} (clearance {self.arm.clearance(q):.3f})')
        self.prev=(dict(raw),q,p,b,v)
        cap=kin.QD_MAX/kin.TICK
        return {k_:int(max(20,min(cap,1.5*d[k_]/dt))) for k_ in '12345'}

# ------------------------------------------------------------------ streaming replay
def minjerk(u):u=min(1.0,max(0.0,u));return u**3*(10-15*u+6*u*u)
class Replay:
    """Time-indexed streaming replay. step(now) -> (raw targets 1..6, goal speeds); raises -> hold.
    Construction validates the whole path (current bias, nominal clock) through a fresh Gate."""
    def __init__(self,arm,head,samples,raw_now,speed=1.0,bias=((0,0,0),0.0),lim=None):
        if not 0.05<=speed<=1.0:raise ValueError('speed must be 0.05..1 (never faster than the demo)')
        self.arm=arm;self.name=head.get('name');self.lim=lim or limits(arm,samples)
        g,R=resample(samples);self.R=R;self.Q=np.array([arm.q(_d(r)) for r in R]);self.g=g
        vpeak=float(np.max(np.abs(np.diff(self.Q,axis=0)))*RATE) if len(g)>1 else 0.0
        self.speed=min(speed,0.9*kin.QD_MAX/vpeak) if vpeak>0 else speed
        self.Td=float(g[-1])/self.speed
        self.raw0={str(k):int(v) for k,v in raw_now.items()};self.q0=arm.q(self.raw0)
        self.bias,self.yaw=clamp_bias(*bias);self.beff,self.yeff=self.bias.copy(),self.yaw
        qs=biased(arm,self.Q[0],self.bias)[0];qs[0]+=self.yaw   # first frame, biased
        dmax=float(np.max(np.abs(qs-self.q0)));self.Ta=0.0 if dmax<0.01 else max(0.6,1.875*dmax/APPROACH_QD)
        self.T=self.Ta+self.Td
        if self.T>MAX_TRAJ_S:raise ValueError(f'replay {self.T:.1f}s > {MAX_TRAJ_S}s (posture rule); split the demo')
        self.dq=None;self.t_last=None;self.n=0;self.gate=Gate(arm,self.lim);self.corr=np.zeros(5);self.prev_target=None
        # dry run: every nominal setpoint through the same gate
        self.gate.reset(self.raw0)
        for t in np.arange(1/RATE,self.T+1e-9,1/RATE):self.setpoint(float(t),1/RATE)
        self.gate.reset(self.raw0);self.dq=None;self.beff,self.yeff=self.bias.copy(),self.yaw
    def set_bias(self,xyz,yaw=0.0):self.bias,self.yaw=clamp_bias(xyz,yaw);return self.bias,self.yaw
    def ref(self,t):
        """demo joint vector (5) + gripper at replay time t (after the approach)"""
        s=min(max(0.0,(t-self.Ta)*self.speed),float(self.g[-1]))
        return np.array([np.interp(s,self.g,self.Q[:,j]) for j in range(5)]),float(np.interp(s,self.g,self.R[:,5]))
    def setpoint(self,t,dt):
        raw=self.target(t,dt);return raw,self.gate.check(raw,dt)
    def target(self,t,dt):
        """raw setpoint at replay time t (ramps the effective bias by dt); NOT gated - setpoint() is"""
        self.beff=ramp(self.beff,self.bias,dt,BIAS_RATE);self.yeff=float(ramp([self.yeff],[self.yaw],dt,YAW_RATE)[0])
        if t<self.Ta:
            qr,_=self.ref(self.Ta);qb,self.dq=biased(self.arm,qr,self.beff,self.dq);qb[0]+=self.yeff
            u=minjerk(t/self.Ta);q=self.q0+(qb-self.q0)*u
            grip=self.raw0['6']+(self.R[0,5]-self.raw0['6'])*u
        else:
            qr,grip=self.ref(t);q,self.dq=biased(self.arm,qr,self.beff,self.dq);q=q.copy();q[0]+=self.yeff
        return {**self.arm.raw(q),'6':int(round(grip))}
    def step(self,t,pos=None):
        """setpoint at wall time t; pos (present raw) feeds the residual correction (joints 2-4, clamped)"""
        dt=1/RATE if self.t_last is None else t-self.t_last
        self.t_last=t;self.n+=1
        if pos is not None and self.prev_target is not None:
            e=np.array([self.prev_target[str(k)]-pos[str(k)] for k in range(1,6)],float);e[[0,4]]=0
            self.corr=np.clip(self.corr+KI*min(dt,0.1)*e,-I_MAX,I_MAX)
        raw=self.target(min(t,self.T),dt);self.prev_target=dict(raw)
        raw={**{str(k):int(round(raw[str(k)]+self.corr[k-1])) for k in range(1,6)},'6':raw['6']}
        return raw,self.gate.check(raw,dt)
    def done(self,t):return t>=self.T
    def info(self,t=None):
        return {'demo':self.name,'speed':round(self.speed,3),'T':round(self.T,2),'approach_s':round(self.Ta,2),
                't':round(min(t,self.T),2) if t is not None else None,'steps':self.n,
                'bias':[round(float(x),4) for x in self.bias],'yaw':round(self.yaw,3),
                'bias_eff':[round(float(x),4) for x in self.beff],'corr':[round(float(x),1) for x in self.corr],'limits':self.lim}

# ------------------------------------------------------------------ evidence
def compare(demo_samples,run_samples,speed=1.0,bias=(0,0,0)):
    """executed run (recorded during a replay) vs demo(+bias): aligns motion onset + best servo lag;
    returns dict(mean_mm, max_mm, offset_mm = mean(exec - demo), lag_s, onset_s, rows=[(t, demo tcp, exec tcp)])"""
    b=np.asarray(bias,float);te=np.array([s['t'] for s in run_samples]);PE=np.array([s['tcp'] for s in run_samples])
    RE=np.array([s['raw'] for s in run_samples]);td=np.array([s['t'] for s in demo_samples]);PD=np.array([s['tcp'] for s in demo_samples])
    mv=np.where(np.max(np.abs(RE[:,:5]-RE[0,:5]),1)>4)[0];t0=float(te[mv[0]]) if len(mv) else 0.0;best=None
    for lag in np.arange(-0.5,1.5,0.02):
        tt=t0-0.1+lag+td/speed;Pi=np.stack([np.interp(tt,te,PE[:,j]) for j in range(3)],1);e=np.linalg.norm(Pi-(PD+b),axis=1)
        if best is None or e.mean()<best[0]:best=(float(e.mean()),float(lag),e,Pi)
    m,lag,e,Pi=best;k=range(0,len(PD),max(1,len(PD)//6))
    return {'mean_mm':round(m*1000,1),'max_mm':round(float(e.max())*1000,1),'offset_mm':np.round((Pi-PD).mean(0)*1000,1).tolist(),
            'lag_s':round(lag,2),'onset_s':round(t0,2),'rows':[(round(float(td[i]),1),np.round(PD[i],3).tolist(),np.round(Pi[i],3).tolist()) for i in k]}
