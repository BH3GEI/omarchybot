"""pose.py set 4=1000 [2=..]  -> hold every arm joint (torque on), move the named joints slowly, exit holding.
   pose.py home              -> back to the saved home, restore original torque (off)."""
import sys,time,json,glob,os,subprocess
import fcntl
_LOCK=open('/tmp/newbot_arm.lock','w')
try:fcntl.flock(_LOCK,fcntl.LOCK_EX|fcntl.LOCK_NB)
except OSError:raise SystemExit('ARM BUSY: another pose.py holds /tmp/newbot_arm.lock')
sys.path.insert(0,'/home/HwHiAiUser/calibrate-so101')
import test_chassis_and_arm as T
def _retry(f):
    def g(*a,**k):
        for i in range(4):
            try:return f(*a,**k)
            except RuntimeError:
                if i==3:raise
                time.sleep(0.02)
    return g
for _n in ('read1','read2','write1','write2'):setattr(T.ServoBus,_n,_retry(getattr(T.ServoBus,_n)))
HOME='/tmp/newbot_home.json';SPEED=150;ACC=20;MARGIN=20
J2MAX=int(os.environ.get("J2MAX","400"))
if len(sys.argv)>1 and sys.argv[1]=='home':J2MAX=900   # folding home only lowers the shoulder load
def sm(v,bits):return -(v&((1<<bits)-1)) if v&(1<<bits) else v
def _arm(p):
    with T.ServoBus(p) as b:return b.ping(1) is not None
def _pick(env,test):
    """ARM_PORT/BASE_PORT env wins; else the single matching bus. Several matches (e.g. a 2nd arm board plugged in) -> refuse instead of guessing."""
    if os.environ.get(env):return os.environ[env]
    m=[p for p in sorted(glob.glob('/dev/serial/by-id/usb-1a86*')) if test(p)]
    if len(m)!=1:raise SystemExit(f'{env}: {len(m)} matching buses {m}; set {env}=/dev/serial/by-id/...')
    return m[0]
port=_pick('ARM_PORT',_arm)
with T.ServoBus(port) as b:
    ids=range(1,7)
    if not os.path.exists(HOME):
        st={i:dict(pos=b.read2(i,T.ADDR_PRESENT_POS),lo=b.read2(i,T.ADDR_MIN_LIMIT),hi=b.read2(i,T.ADDR_MAX_LIMIT),torque=b.read1(i,T.ADDR_TORQUE)) for i in ids}
        json.dump(st,open(HOME,'w'))
    st={int(k):v for k,v in json.load(open(HOME)).items()}
    home={i:min(max(st[i]['pos'],st[i]['lo']),st[i]['hi']) for i in ids}
    def move(targets,secs=None):
        start={i:b.read2(i,T.ADDR_PRESENT_POS) for i in targets}
        for i,t in targets.items():b.write2(i,T.ADDR_GOAL_POS,t)
        t0=time.time();bad=0
        # real speed is ~2/3 of the goal speed: wait until settled (|err|<=40 and still) or a generous timeout
        tmax=secs or 3+max(abs(t-b.read2(i,T.ADDR_PRESENT_POS)) for i,t in targets.items())/SPEED*3;still=0
        while time.time()-t0<tmax:
            if all(abs(b.read2(i,T.ADDR_PRESENT_POS)-t)<=40 and abs(sm(b.read2(i,T.ADDR_PRESENT_SPEED),15))<5 for i,t in targets.items()):
                still+=1
                if still>=4:break
            else:still=0
            ld={i:sm(b.read2(i,60),10) for i in ids};tp={i:b.read1(i,T.ADDR_PRESENT_TEMP) for i in targets}
            # owner: keep the centre of mass back; the shoulder bearing is 3D-printed -> watch j2 load closely
            bad=bad+1 if any(abs(v)>900 for v in ld.values()) or abs(ld[2])>J2MAX or any(v>=55 for v in tp.values()) else 0
            if bad>=3:
                # go back to where this move started (a pose that was safe), then stop; retreating lowers the load
                for i in targets:b.write2(i,T.ADDR_GOAL_POS,start[i])
                t1=time.time()
                while time.time()-t1<8 and any(abs(b.read2(i,T.ADDR_PRESENT_POS)-start[i])>40 for i in targets):time.sleep(0.1)
                raise SystemExit(f'STOP load {ld} temp {tp} (reverted to the start of the move)')
            time.sleep(0.05)
    if sys.argv[1]=='set':
        tg={int(k):int(v) for k,v in (a.split('=') for a in sys.argv[2:])}
        for i,t in tg.items():assert st[i]['lo']+MARGIN<=t<=st[i]['hi']-MARGIN,f'j{i} {t} outside limits'
        if not b.read1(1,T.ADDR_TORQUE):
            for i in ids:b.write2(i,T.ADDR_GOAL_POS,b.read2(i,T.ADDR_PRESENT_POS));b.write2(i,T.ADDR_SPEED,SPEED);b.write1(i,T.ADDR_ACC,ACC)
            for i in ids:b.write1(i,T.ADDR_TORQUE,1)
            time.sleep(0.5)
        move(tg)
    elif sys.argv[1]=='home':
        move({i:home[i] for i in ids})
        for i in ids:b.write1(i,T.ADDR_TORQUE,st[i]['torque'])
        os.remove(HOME)
    out={i:dict(pos=b.read2(i,T.ADDR_PRESENT_POS),load=sm(b.read2(i,60),10),temp=b.read1(i,T.ADDR_PRESENT_TEMP)) for i in ids}
    json.dump({'time':time.time(),'joints':out},open('/tmp/newbot_state.json','w'));print(json.dumps(out))
