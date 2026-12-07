"""Short-hand robot CLI. Bots: A, B, AB (parallel).
  bot.py s                      state of both
  bot.py j B 2+150 3-120 [t=3]  joints: relative (+/-) or absolute (=)
  bot.py v AB .04 0 0 [t=1]     base velocity vx vy wz for t seconds
  bot.py g B open|close         gripper
  bot.py c AB                   RGB snapshot -> evidence/<bot>-now.jpg
  bot.py d                      B depth snapshot + purple duck xyz (camera frame, m)
  bot.py fk AB                  gripper TCP xyz (m, arm base frame: x fwd, z up from arm mount), pitch, reach
  bot.py goto B x y z [p=.6] [t=1.5]  TCP to xyz (m, arm base frame), optional tool pitch (rad, +down);
                                split into pose commands of <=350 ticks; t = seconds per segment (default: speed cap)
  bot.py up AB [seconds]        (re)start flow
  bot.py p 300,400 380,440      depth xyz at pixels of last B depth snapshot
  bot.py z AB [n]               squeeze n times around current grip (tighten 120, release)
  bot.py grab B [off=.06]       one shot: aim wrist at duck, drive in, close, squeeze 3x
  bot.py teach A <name> [s=20]  kinesthetic demo: joints 1-5 limp (owner moves the arm), ~30 Hz -> skills/<name>/demo.jsonl
  bot.py rec A <name> start|stop  record ANY motion (agent-driven, controller-executed) as a demo on the robot
  bot.py replay A <name> [speed=.5]  stream skills/<name>/demo.jsonl through the safety gate (+ live bias);
                                executed path logged -> evidence/replay/
  bot.py bias A [x= y= z= yaw=] | reset | show   live xyz (m, arm base frame) / yaw (rad) bias, capped
  bot.py demos [A]              list demos (robot + skills/);  bot.py pull A <name>  robot demo -> skills/<name>/
  bot.py cmp <name> <run.jsonl> [speed=1] [x= y= z=]  executed path vs demo(+bias): mean/max error, offset
  bot.py fromlog B <name> <t0> <t1> [meta='{json}']  past run in the bot's events.jsonl (unix-time window, 5 Hz) -> demo
  bot.py stop A                 stop whatever runs (replay/teach end -> hold)
  any command + trailing '+d'   then run d
"""
import sys,json,concurrent.futures
from pathlib import Path
import numpy as np
from PIL import Image
from client import api,command,camera,start
import depth

def short(s):return {k:v['pos'] for k,v in s['hardware']['joints'].items()}
def joints(b,specs,t):
    cur=short(api(b));tg={}
    for x in specs:
        if '=' in x:k,v=x.split('=');tg[k]=int(v)
        else:
            i=1+max(x.find('+',1),x.find('-',1));k=x[:i-1];tg[k]=cur[k]+int(x[i-1:])
    r=command(b,'joints',targets=tg,duration=t)
    after=short(r['state'])
    return f"{b} {r['result']['status']} "+' '.join(f"{k}:{cur[k]}->{after[k]}(goal {tg[k]})" for k in tg)
def vel(b,v,t):
    r=command(b,'velocity',velocity=v,duration=t);return f"{b} {r['result']['status']} wheels={r['state']['hardware']['wheel_speed']}"
def grip(b,how):
    p=short(api(b))['6'];return joints(b,[f"6={min(3000,p+350) if how=='open' else max(2000,p-350)}"],2)
def close(b):
    # step <=350 per command (controller rejects >400); stop once the jaw stalls on the object
    out=[]
    for _ in range(4):
        p=short(api(b))['6'];r=joints(b,[f"6={max(2000,p-350)}"],1);out.append(r)
        if short(api(b))['6']>p-150:break
    return '\n'.join(out)
def squeeze(b,n):
    base=short(api(b))['6'];out=[]
    for _ in range(n):
        out.append(joints(b,[f"6={base+150}"],.6));out.append(joints(b,[f"6={base-40}"],.6))
    return '\n'.join(out)
def locate():
    depth.capture()
    a=np.asarray(Image.open('evidence/B-depth-latest.jpg').convert('RGB')).astype(int)
    ys,xs=np.nonzero((a[...,2]-np.maximum(a[...,0],a[...,1])>45)&(a[...,2]>110))
    if len(xs)<200:raise RuntimeError('duck not seen')
    u,v=int(np.median(xs)),int(np.median(ys));return u,v,depth.point(u,v,6)
def grab(b,off):
    u,v,xyz=locate();print('duck',u,v,xyz,flush=True)
    # jaws sit at the bottom-centre of the wrist image: pitch wrist so the duck lands there (11.4 ticks/deg, fy~461px/rad)
    dv=380-v
    if abs(dv)>20:print(joints(b,[f"4{-round(dv/461*57.3*11.4):+d}"],1.5),flush=True)
    dist=max(0,min(.12,xyz[2]-off))
    if dist>.01:print(vel(b,[.04,-xyz[0]/(dist/.04) if dist else 0,0],dist/.04),flush=True)
    print(close(b),flush=True)
    return squeeze(b,3)
def duck():
    depth.capture()
    a=np.asarray(Image.open('evidence/B-depth-latest.jpg').convert('RGB')).astype(int)
    m=(a[...,2]-np.maximum(a[...,0],a[...,1])>45)&(a[...,2]>110)
    ys,xs=np.nonzero(m)
    if len(xs)<200:return 'duck not seen (%d px)'%len(xs)
    u,v=int(np.median(xs)),int(np.median(ys))
    # TODO(arm frame): duck in arm base frame = T_base_gripper(q) @ T_gripper_cam @ p_cam. T_gripper_cam (the
    # Gemini 335 mount on B's wrist, 6-DoF w.r.t. URDF gripper_link) is UNMEASURED: needs hand-eye calibration
    # (fixed AprilTag/checkerboard seen from >=5 arm poses, solve AX=XB) or a jig measurement of the mount.
    return f"duck px=({u},{v}) n={len(xs)} xyz={depth.point(u,v,6)} (camera frame; arm frame TODO: wrist camera extrinsics unmeasured)"
def arm(b,s):
    import kin
    raw={k:v['pos'] for k,v in s['hardware']['joints'].items()}
    return raw,s.get('arm') or kin.Arm(kin.CAL[b]).view(raw)
def fk(b):
    raw,v=arm(b,api(b));return f"{b} tcp={v['tcp']} pitch={v['pitch']} reach={v['reach']} q={v['q']}"
def goto(b,xyz,pitch,t):
    import kin
    s=api(b);raw,v=arm(b,s);a=kin.Arm(kin.CAL[b]);p0=np.array(v['tcp']);x=np.array(xyz,float)
    for n in range(1,40):  # local dry run: fewest straight-line segments with every joint step <=350 ticks
        cur=dict(raw);plan=[]
        try:
            for i in range(1,n+1):
                pi=None if pitch is None else v['pitch']+(pitch-v['pitch'])*i/n
                tg=a.ik((p0+(x-p0)*i/n).tolist(),cur,pi);d=max(abs(tg[k]-cur[k]) for k in tg)
                if d>350:raise ValueError('step')
                plan.append(((p0+(x-p0)*i/n).round(4).tolist(),pi,t or min(3,round(kin.min_duration(d,kin.QD_MAX)*1.15+.1,2))));cur.update(tg)
            break
        except ValueError as e:
            if 'step' not in str(e):raise
    else:raise RuntimeError('no plan')
    out=[]
    for xi,pi,ti in plan:
        r=command(b,'pose',xyz=xi,duration=ti,**({} if pi is None else {'pitch':round(pi,3)}))
        out.append(f"{b} {r['result']['status']} -> {xi} tcp={arm(b,r['state'])[1]['tcp']}")
        if r['result']['status']!='done':break
    return '\n'.join(out)
# ---------------------------------------------------------------- demos (WetRobo method: demo.py, skills/)
SKILLS=Path(__file__).resolve().parent/'skills'
def kv(args):return {x.split('=')[0]:x.split('=',1)[1] for x in args if '=' in x}
def submit(b,kind,**kw):
    """send one command; return its first result (running/done) or raise on rejection"""
    import uuid,time
    p={'id':uuid.uuid4().hex,'kind':kind,**kw};api(b,p);end=time.monotonic()+15
    while time.monotonic()<end:
        s=api(b);r=s['results'].get(p['id']);l=s.get('last_command') or {}
        if l.get('id')==p['id'] and l.get('status')=='rejected':raise RuntimeError(f"{kind} rejected: {l.get('error')}")
        if r:return r,s
    raise TimeoutError(kind)
def demo_file(name):return SKILLS/name/'demo.jsonl'
def push(b,name):
    from remote import remote
    from deploy import DEST
    f=demo_file(name)
    if not f.exists():return False
    r=remote(b,f'mkdir -p ~/{DEST}/demos && cat > ~/{DEST}/demos/{name}.jsonl',f.read_bytes())
    if r.returncode:raise RuntimeError(r.stderr.decode())
    return True
def pull(b,name,dest=None):
    from remote import remote
    from deploy import DEST
    r=remote(b,f'cat ~/{DEST}/demos/{name}.jsonl')
    if r.returncode:raise RuntimeError(f'{b}: no demo {name}')
    dest=Path(dest) if dest else demo_file(name);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(r.stdout)
    return dest
def summary(path):
    import demo
    h,S=demo.load(path);P=np.array([s['tcp'] for s in S])
    return f"{h['name']}: {len(S)} samples {S[-1]['t']:.1f}s source={h['source']} bot={h['bot']} tcp start {P[0].round(3).tolist()} end {P[-1].round(3).tolist()} min {P.min(0).round(3).tolist()} max {P.max(0).round(3).tolist()}"
def watch(b,ident,every=0.5):
    import time
    while True:
        s=api(b);r=s['results'].get(ident,{});tr=s.get('traj') or {}
        v=s.get('arm') or {}
        print(f"  t={tr.get('t')}/{tr.get('T')} tcp={v.get('tcp')} bias_eff={tr.get('bias_eff')} rec={(s.get('recording') or {}).get('samples')}",flush=True)
        if r.get('status')!='running':return r,s
        time.sleep(every)
def teach(b,name,sec):
    import time
    print(f"OWNER: hold {b}'s arm NOW with one hand under the upper arm. In 3 s joints 1-5 go limp for {sec:.0f} s;"
          f" move it through the task, end where you started. Gripper: './b g {b} open|close'. End early: './b stop {b}'.",flush=True)
    time.sleep(3);r,s=submit(b,'teach',name=name,seconds=sec);r,s=watch(b,s['active']['id'],1.0)
    print(f"{b} teach {r.get('status')} {s.get('recording')}");print('saved',pull(b,name));return summary(demo_file(name))
def replay(b,name,speed,log=True):
    import time
    pushed=push(b,name)
    run=f"{name}-run-{time.strftime('%H%M%S')}"
    if log:submit(b,'record',action='start',name=run,source='record',meta={'replay_of':name,'speed':speed})
    try:
        r,s=submit(b,'traj',demo=name,speed=speed);tr=s.get('traj') or {}
        print(f"{b} replay {name} (pushed={pushed}) speed={tr.get('speed')} T={tr.get('T')}s approach={tr.get('approach_s')}s bias={tr.get('bias')} caps: step {tr.get('limits',{}).get('max_step_ticks')} ticks / {tr.get('limits',{}).get('max_step_m')} m",flush=True)
        r,s=watch(b,s['active']['id'])
    finally:
        if log:time.sleep(0.5);submit(b,'record',action='stop')
    tr=s.get('traj') or {}
    out=f"{b} replay {r.get('status')} steps={tr.get('steps')} error={tr.get('error')} final tcp={s['arm']['tcp']}"
    if log:dest=pull(b,run,Path('evidence')/'replay'/f'{b}-{run}.jsonl');out+=f"\n  executed path -> {dest}\n  {summary(dest)}"
    if log and r.get('status')=='done':out+='\n  '+cmp(demo_file(name),dest,tr.get('speed') or speed,tr.get('bias') or (0,0,0))
    return out
def bias(b,args):
    if args[:1]==['reset']:r,s=submit(b,'bias',reset=True)
    elif args[:1] in (['show'],[]):s=api(b);return f"{b} bias={s.get('bias')} traj={ {k:(s.get('traj') or {}).get(k) for k in ('demo','t','T','bias_eff','status','error')} }"
    else:
        cur=api(b).get('bias') or {'xyz':[0,0,0],'yaw':0};x=kv(args);xyz=[float(x.get(k,cur['xyz'][i])) for i,k in enumerate('xyz')]
        r,s=submit(b,'bias',xyz=xyz,yaw=float(x.get('yaw',cur['yaw'])))
    return f"{b} bias -> {r}"
def cmp(demo_path,run_path,speed=1.0,bias=(0,0,0)):
    import demo
    c=demo.compare(demo.load(demo_path)[1],demo.load(run_path)[1],float(speed),[float(x) for x in bias])
    return (f"executed vs demo{'+bias '+str(list(bias)) if any(bias) else ''}: mean {c['mean_mm']} mm, max {c['max_mm']} mm, "
            f"mean offset {c['offset_mm']} mm (servo lag {c['lag_s']} s)\n"+'\n'.join(f"    t={t} demo {d} exec {e}" for t,d,e in c['rows']))
def fromlog(b,name,t0,t1,meta=None):
    """turn a past controller run (the bot's events.jsonl, 5 Hz) into demos/<name>.jsonl ON the robot, then pull it"""
    from remote import remote
    from deploy import DEST
    code=f"""import json,kin,demo
rows=[json.loads(l) for l in open('events.jsonl') if '"time": ' in l]
arm=kin.Arm(kin.CAL['{b}']);S=demo.from_events(rows,arm,{float(t0)},{float(t1)})
assert len(S)>=2,'no samples in window'
demo.save('demos/{name}.jsonl',demo.header('{name}','{b}','events',arm.rng,{meta or {}!r},rate=5.0),S);print(len(S))"""
    r=remote(b,f'cd ~/{DEST} && mkdir -p demos && /home/HwHiAiUser/.conda/envs/gosim/bin/python -',code.encode(),timeout=120)
    if r.returncode:raise RuntimeError(r.stderr.decode()[-800:])
    return f"{b} demos/{name}.jsonl samples={r.stdout.decode().strip()} -> {pull(b,name)}\n{summary(demo_file(name))}"
def demos(b):
    from remote import remote
    from deploy import DEST
    r=remote(b,f'ls -l ~/{DEST}/demos 2>/dev/null | tail -n +2')
    loc=sorted(p.parent.name for p in SKILLS.glob('*/demo.jsonl'))
    return f"{b} on-robot demos:\n{r.stdout.decode().rstrip() or '  (none)'}\nlocal skills with demo.jsonl: {loc}"
def each(bots,fn):
    with concurrent.futures.ThreadPoolExecutor() as ex:
        fs=[ex.submit(fn,b) for b in bots]
        for f in fs:
            try:print(f.result())
            except Exception as e:print('ERR',str(e)[-400:])
if __name__=='__main__':
    a=sys.argv[1:];then=a[-1]=='+d'
    if then:a.pop()
    op=a[0]
    t=float(a.pop()[2:]) if a[-1].startswith('t=') else None
    if op=='s':each('AB',lambda b:f"{b} fault={(s:=api(b))['fault']} {short(s)} wheels={s['hardware']['wheel_speed']}")
    elif op=='j':each(a[1],lambda b:joints(b,a[2:],t or 3))
    elif op=='v':each(a[1],lambda b:vel(b,[float(x) for x in a[2:5]],t or 1))
    elif op=='g':each(a[1],lambda b:grip(b,a[2]))
    elif op=='c':each(a[1],lambda b:camera(b,f'evidence/{b}-now.jpg') or f'{b} evidence/{b}-now.jpg')
    elif op=='d':print(duck())
    elif op=='fk':each(a[1],fk)
    elif op=='goto':
        pitch=next((float(x[2:]) for x in a if x.startswith('p=')),None)
        print(goto(a[1],[float(x) for x in a[2:5]],pitch,t))
    elif op=='z':each(a[1],lambda b:squeeze(b,int(a[2]) if len(a)>2 else 3))
    elif op=='grab':print(grab(a[1],float(a[2].split('=')[1]) if len(a)>2 else .06))
    elif op=='p':[print(x,depth.point(*map(int,x.split(',')))) for x in a[1:]]
    elif op=='teach':print(teach(a[1],a[2],float(kv(a).get('s',20))))
    elif op=='rec':print(submit(a[1],'record',action=a[3],name=a[2])[0])
    elif op=='replay':print(replay(a[1],a[2],float(kv(a).get('speed',a[3] if len(a)>3 and '=' not in a[3] else .5))))
    elif op=='bias':print(bias(a[1],a[2:]))
    elif op=='demos':print(demos(a[1] if len(a)>1 else 'A'))
    elif op=='pull':print(pull(a[1],a[2]),summary(demo_file(a[2])))
    elif op=='cmp':print(cmp(demo_file(a[1]),a[2],float(kv(a).get('speed',1)),[float(kv(a).get(k,0)) for k in 'xyz']))
    elif op=='fromlog':print(fromlog(a[1],a[2],float(a[3]),float(a[4]),json.loads(kv(a).get('meta','{}'))))
    elif op=='stop':print(submit(a[1],'stop')[0])
    elif op=='up':each(a[1],lambda b:f"{b} pid {start(b,int(a[2]) if len(a)>2 else 1800).strip()}")
    if then and op!='d':print(duck())
