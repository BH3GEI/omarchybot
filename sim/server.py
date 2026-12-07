"""Twin robot server: the REAL controller stack (core.Controller + kin safety gate) driving a MuJoCo twin of B.

    .venv/bin/python server.py [--scene valve] [--seed 0] [--error none|fitted|random] [--rate 1.0] [--port 8877]

HTTP API = the bot's loopback gateway (gateway.py), so client code is unchanged (client.py: DORA_SIM=http://...):
  GET  /            state view (same JSON as on the bot: controller snapshot + hardware + arm view)
  POST /            command {id, kind, ...} -> queued (kinds: joints pose velocity stop lease traj teach record bias)
  GET  /camera      head camera JPEG            GET /wrist.jpg   wrist colour JPEG
  GET  /rgbd        wrist RGB-D as .npz: rgb uint8 HxWx3, depth uint16 mm (Orbbec convention: true = mm/1000*scale,
                    0 = invalid < 0.12 m), intrinsics, raw joints at capture
Twin-only (never on the bot):
  POST /sim/reset   {"scene":..., "seed":..., "error":...}     GET /sim/truth  object poses (world + B arm frame),
                    valve angle, true TCP, B base pose, injected model error
Servos emulate STS3215 position mode: goal position, goal speed (ticks/s, 0 = max), ACC ramp, torque on/off, gripper
stalls on contact (present position stays above the commanded close = the grasp signal the skills use).
Time: the controller runs on SIMULATED time; --rate scales it to wall clock (rate 0 = as fast as possible)."""
import sys,os,json,time,math,threading,queue,io,argparse
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'core'));sys.path.insert(0,str(HERE))
import numpy as np,mujoco
from PIL import Image
import twin,kin
from core import Controller

TICK=kin.TICK;VMAX=3400.0   # STS3215 no-load ~ 0.2 s/60 deg ~ 3400 ticks/s at 12 V
class Servo:
    """one STS3215 in position mode: trapezoidal profile on the goal with goal speed + ACC (register x100 ticks/s^2)"""
    def __init__(s,pos):s.goal=s.sp=float(pos);s.v=0.0;s.speed=0;s.acc=10;s.torque=0
    def step(s,dt):
        vmax=VMAX if s.speed<=0 else min(VMAX,s.speed);a=1e9 if s.acc<=0 else s.acc*100.0
        e=s.goal-s.sp
        vstop=math.copysign(math.sqrt(2*a*abs(e)),e)     # fastest velocity that can still stop at the goal
        vt=max(-vmax,min(vmax,vstop))
        s.v+=max(-a*dt,min(a*dt,vt-s.v))
        if abs(e)<=abs(s.v*dt):s.sp=s.goal;s.v=0.0
        else:s.sp+=s.v*dt

class Twin:
    def __init__(s,scene='valve',seed=0,error='random',xml=None,delta=None,render=True,slip='nominal'):
        s.lock=threading.RLock();s.reset(scene,seed,error,xml,delta,render,slip)
    def reset(s,scene,seed,error,xml=None,delta=None,render=True,slip='nominal'):
        """xml/delta override the scene/error (world-model rollouts build their own belief scene); render=False skips GL"""
        with s.lock:
            s.scene,s.seed,s.error=scene,seed,error
            s.m=mujoco.MjModel.from_xml_string(xml or twin.build(scene,seed));s.d=mujoco.MjData(s.m)
            s.rng={str(k):v for k,v in kin.CAL['B'].items()};s.mid={k:(a+b)/2 for k,(a,b) in s.rng.items()}
            s.arm=kin.Arm(kin.CAL['B'],'B')
            if error=='none':s.delta=s.arm.delta.copy()
            elif error=='fitted':s.delta=np.array(json.load(open(HERE/'truth_B.json'))['delta_true'])
            else:   # random model error per episode: joints 2-4 ~ N(0, 0.04 rad) around the controller's model (~2-4 cm at the TCP)
                r=np.random.default_rng(seed+7919);s.delta=s.arm.delta+np.r_[0,r.normal(0,twin.JOINT_ERR_SIGMA,3),0]
            if delta is not None:s.delta=np.asarray(delta,float)
            s.jid=[s.m.joint(n).id for n in twin.JOINTS];s.qadr=[s.m.jnt_qposadr[j] for j in s.jid]
            s.aid=[s.m.actuator(n).id for n in twin.JOINTS]
            s.gain0=s.m.actuator_gainprm[:,0].copy();s.bias0=s.m.actuator_biasprm[:,:3].copy()
            # start folded at rest (A's verified rest), gripper closed-ish like a parked bot
            rest=s.arm.raw(np.array([0,kin.REST['2'],kin.REST['3'],kin.REST['4'],0]))
            raw0={**{k:int(s.mid[k]) for k in s.mid},**rest,'6':2100}
            s.servo={k:Servo(raw0[k]) for k in raw0}
            for k in raw0:s.d.qpos[s.qadr[int(k)-1]]=s.raw2q(k,raw0[k])
            for k in s.servo:s.set_torque(k,1);s.d.ctrl[s.aid[int(k)-1]]=s.raw2q(k,raw0[k])   # parked bots keep torque from the last session
            # base slip (fit_base.py -> base_B.json): the commanded body velocity is what the wheel odometry reports;
            # the chassis moves by the fitted model. none = kinematic (old twin), nominal = deterministic part (turns
            # reach 0.79 of the odometry), random = nominal + per-segment yaw drift / turn-scale noise (seeded),
            # drag = the 2026-11-06 condition (forward 0.79 of odometry and +18.5 deg yaw per 0.28 m).
            BM=json.load(open(HERE/'base_B.json'));s.slip=slip;s.slip_p=dict(sx=1,sy=1,sw=1,kx=0,ky=0,sig=0,sig_w=0) if slip=='none' else dict(BM['drag' if slip=='drag' else 'nominal'])
            if slip in ('nominal','drag'):s.slip_p.update(sig=0,sig_w=0)
            s.slip_rng=np.random.default_rng(seed+104729);s._seg=None;s._seg_e=(0.0,1.0)
            s.sag=twin.Sag(s.m)   # elbow encoder-to-link compliance (twin.Sag), stopped by the real elbow hard stop
            s.m.jnt_range[s.m.joint('elbow_flex').id,1]=s.raw2q('3',twin.ELBOW_STOP['B'])
            s.base_cmd=np.zeros(3);mujoco.mj_forward(s.m,s.d)
            for _ in range(200):mujoco.mj_step(s.m,s.d)   # let props settle
            s.d.time=0.0
            if getattr(s,'render',None):s.render.close()
            s.render=mujoco.Renderer(s.m,twin.INTR['h'],twin.INTR['w']) if render else None
    # raw ticks <-> twin joint angles (true geometry = EEPROM angle + hidden delta)
    def raw2q(s,k,raw):
        if k=='6':lo,hi=s.rng['6'];return -0.174533+(raw-lo)/(hi-lo)*1.919863
        return (raw-s.mid[k])*TICK+s.delta[int(k)-1]
    def q2raw(s,k,q):
        if k=='6':lo,hi=s.rng['6'];return lo+(q+0.174533)/1.919863*(hi-lo)
        return s.mid[k]+(q-s.delta[int(k)-1])/TICK
    def set_torque(s,k,on):
        i=s.aid[int(k)-1];s.servo[k].torque=on
        s.m.actuator_gainprm[i,0]=s.gain0[i] if on else 0;s.m.actuator_biasprm[i,:3]=s.bias0[i] if on else 0
    def _step_cache(s):
        """ids and bound methods looked up once (name lookups in the 2 ms inner loop were ~15% of a rollout)"""
        m=s.m;s._yawadr=m.jnt_qposadr[m.joint('base_yaw').id];s._vid=(m.actuator('v_x').id,m.actuator('v_y').id,m.actuator('v_yaw').id)
        s._park_dofs=[(m.jnt_dofadr[m.joint(j).id],dmp) for j,dmp in (('base_x',3e4),('base_y',3e4),('base_yaw',3e3))]
        s._srv=[(sv,s.aid[int(k)-1],k) for k,sv in s.servo.items()];s._lastsp={};s._sv3=s.servo['3']
    def step(s,n=1):
        with s.lock:
            if getattr(s,'_srv_m',None) is not s.m:s._step_cache();s._srv_m=s.m
            dt=s.m.opt.timestep;d=s.d;ctrl=d.ctrl;mj_step=mujoco.mj_step;m=s.m;vid=s._vid;last=s._lastsp
            for _ in range(n):
                sag=s.sag.update(m,d,s._sv3.torque)   # elbow sag follows the carried torque every physics step
                for sv,a,k in s._srv:
                    if k=='3':   # sagging elbow: its ctrl target moves every step even when the profile is idle
                        if not(sv.v==0.0 and sv.sp==sv.goal):sv.step(dt)
                        ctrl[a]=s.raw2q(k,sv.sp)+sag;continue
                    if sv.v==0.0 and sv.sp==sv.goal and last.get(k)==sv.sp:continue   # idle servo: Servo.step would be an exact no-op
                    sv.step(dt)
                    if last.get(k)!=sv.sp:last[k]=sv.sp;ctrl[a]=s.raw2q(k,sv.sp)   # ctrl only changes when the profile moves
                yaw=d.qpos[s._yawadr];vx,vy,wz=s.base_cmd
                # parked base holds (wheel servos + tyre friction): heavy passive damping while the command is zero.
                # Without it the arm pushing on the valve platform slid the chassis 15 cm back and turned it 6 deg.
                park=0.0 if (vx or vy or wz) else 1.0
                if park!=getattr(s,'_park',None):
                    s._park=park
                    for adr,dmp in s._park_dofs:m.dof_damping[adr]=park*dmp
                if vx or vy or wz:
                    vx,vy,wz=s._slip(vx,vy,wz)   # commanded (odometry) -> true chassis velocity
                    c,si=math.cos(yaw),math.sin(yaw);ctrl[vid[0]]=c*vx-si*vy;ctrl[vid[1]]=si*vx+c*vy;ctrl[vid[2]]=wz
                else:ctrl[vid[0]]=ctrl[vid[1]]=ctrl[vid[2]]=0.0
                mj_step(m,d)
    def _slip(s,vx,vy,wz):
        """commanded (= odometry) body velocity -> true body velocity. A new segment (a changed command) draws its yaw
        drift (rad per metre travelled) and its turn-scale error."""
        P=s.slip_p;key=(vx,vy,wz)
        if key!=s._seg:s._seg=key;s._seg_e=(s.slip_rng.normal(0,P['sig']) if P['sig'] else 0.0,1+s.slip_rng.normal(0,P['sig_w']) if P['sig_w'] else 1.0)
        e,fw=s._seg_e
        return P['sx']*vx,P['sy']*vy,P['sw']*fw*wz+P['kx']*max(vx,0)+P['ky']*abs(vy)+e*math.hypot(vx,vy)
    def present(s,k):return int(round(s.q2raw(k,s.d.qpos[s.qadr[int(k)-1]]-(s.sag.v if k=='3' else 0.0))))
    def clock(s):return s.d.time
    def images(s,cam='wrist',depth=False):   # GL: call on the sim loop thread only (Runtime.call)
        with s.lock:
            if cam=='orbit':   # twin-only third-person view over B's shoulder toward the work area
                cam=mujoco.MjvCamera();B=s.d.body('B');cam.lookat[:]=B.xpos+B.xmat.reshape(3,3)@[0.3,0.0,0.05];cam.distance=0.55
                cam.azimuth=math.degrees(s.d.joint('base_yaw').qpos[0])+235;cam.elevation=-20
            opt=mujoco.MjvOption()
            if cam=='wrist':opt.geomgroup[2]=0   # URDF jaw meshes (see twin.arm_xml): not what the real wrist camera sees
            s.render.update_scene(s.d,cam,opt);rgb=s.render.render().copy();D=None
            if depth:
                s.render.enable_depth_rendering();s.render.update_scene(s.d,cam,opt);D=s.render.render().copy();s.render.disable_depth_rendering()
            raw={k:s.present(k) for k in s.servo}
        return rgb,D,raw
    def truth(s):
        with s.lock:
            d,m=s.d,s.m;B=d.body('B');R=B.xmat.reshape(3,3);o=B.xpos
            def arm_frame(p):return (R.T@(np.asarray(p)-o)).round(4).tolist()
            bodies={}
            for i in range(1,m.nbody):
                b=m.body(i)
                if m.body_parentid[i]==0 and b.name not in('B',):bodies[b.name]={'world':d.xpos[i].round(4).tolist(),'arm':arm_frame(d.xpos[i]),'quat':d.xquat[i].round(4).tolist()}
            out={'time':round(d.time,3),'scene':s.scene,'seed':s.seed,'error':s.error,'bodies':bodies,
                 'tcp_true_arm':arm_frame(d.site('tcp').xpos),'base':{'x':float(d.joint('base_x').qpos[0]),'y':float(d.joint('base_y').qpos[0]),'yaw':float(d.joint('base_yaw').qpos[0])},
                 'delta_true':s.delta.round(4).tolist(),'delta_model':s.arm.delta.round(4).tolist()}
            for n in ('valve',):
                try:out['valve_deg']=round(math.degrees(d.joint(n).qpos[0]),2)
                except KeyError:pass
            out['contacts_gripper']=s._gripper_contacts()
            return out
    def _gripper_contacts(s):
        m,d=s.m,s.d;jaw={m.body(n).id for n in ('moving_jaw_so101_v1_link','gripper_link','rf_fixed_b','rf_moving_b') if mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,n)>=0};names=set()
        for c in d.contact[:d.ncon]:
            b1,b2=m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2]
            for a,b in((b1,b2),(b2,b1)):
                if a in jaw and b not in jaw:
                    r=b
                    while m.body_parentid[r]!=0:r=m.body_parentid[r]
                    names.add(m.body(r).name)
        return sorted(names)

class SimHardware:
    """hardware.Hardware's interface on the twin (what core.Controller calls)"""
    def __init__(s,tw):s.tw=tw;s.held=set();s.wheels=False
    def ranges(s):return {int(k):v for k,v in s.tw.rng.items()}
    def positions(s):return {k:s.tw.present(k) for k in s.tw.servo}
    def validate_joints(s,targets):
        for k,t in targets.items():
            lo,hi=s.tw.rng[str(k)];p=s.tw.present(str(k))
            if not lo<=t<=hi or abs(t-p)>400:raise ValueError('joint limit/step exceeded: '+str(k))
    def joints(s,targets,speeds=None):
        with s.tw.lock:
            for i in range(1,7):
                k=str(i);sv=s.tw.servo[k]
                if i not in s.held:sv.goal=sv.sp=float(s.tw.present(k));sv.v=0
                sv.acc=0 if i==6 else 10
                if i==6:sv.speed=0
                s.tw.set_torque(k,1);s.held.add(i)
            for k,v in (speeds or {}).items():
                if int(k)!=6:s.tw.servo[str(k)].speed=max(1,min(int(v),3000))
            for k,p in targets.items():s.tw.servo[str(k)].goal=float(p)
    def stream(s,targets,speeds):
        with s.tw.lock:
            for k,v in speeds.items():
                if int(k)!=6:s.tw.servo[str(k)].speed=max(1,min(int(v),3000))
            for k,p in targets.items():s.tw.servo[str(k)].goal=float(p)
    def release(s,ids):
        for i in ids:s.tw.set_torque(str(i),0);s.held.discard(int(i))
    def velocity(s,v):s.wheels=True;s.tw.base_cmd=np.array(v,float)
    def stop(s,latch=True):
        s.tw.base_cmd=np.zeros(3)
        if latch:
            for i in s.held:sv=s.tw.servo[str(i)];sv.goal=sv.sp=float(s.tw.present(str(i)));sv.v=0
    def reached(s,c):return all(abs(s.tw.present(str(k))-p)<=20 for k,p in c['targets'].items())
    def state(s):
        joints={k:{'pos':s.tw.present(k),'torque':s.tw.servo[k].torque} for k in s.tw.servo}
        v=s.tw.base_cmd.tolist()
        return {'grip':{'p0':32,'p':128,'torque_limit':1000},'joints':joints,'wheel_speed':{},'body_velocity':v,'time':time.time(),'sim_time':round(s.tw.d.time,3)}
    def close(s):pass

class Runtime:
    def __init__(s,args):
        s.args=args;s.tw=Twin(args.scene,args.seed,args.error,slip=args.slip);s.cmdq=queue.Queue(8);s.calls=queue.Queue();s.view={'ready':False};s.last_command=None;s._mk()
    def _mk(s):
        s.hw=SimHardware(s.tw);s.ctl=Controller(s.hw,clock=s.tw.clock,arm=kin.Arm(s.hw.ranges(),'B'))
        s.ctl.demo_dir=str(HERE/'out'/'demos')
    def reset(s,scene,seed,error):
        with s.tw.lock:s.tw.reset(scene,seed,error,slip=s.args.slip);s._mk();s.last_command=None
    def call(s,fn,*a,timeout=20):
        """run fn on the sim loop thread (OpenGL context owner on macOS) and wait for its result"""
        box={};ev=threading.Event();s.calls.put((fn,a,box,ev))
        if not ev.wait(timeout):raise TimeoutError('sim loop busy')
        if 'e' in box:raise box['e']
        return box['r']
    def loop(s):
        dt=s.tw.m.opt.timestep;per=10   # controller tick every 10 physics steps = 50 Hz (dora timer 20 ms)
        t0=time.monotonic();s0=s.tw.d.time
        while True:
            with s.tw.lock:
                while not s.cmdq.empty():
                    c=s.cmdq.get_nowait();c['_received']=s.tw.clock()
                    try:s.last_command={'id':c.get('id'),**s.ctl.submit(c)}
                    except Exception as e:s.last_command={'id':c.get('id'),'status':'rejected','error':str(e)}
                while not s.calls.empty():
                    fn,a,box,ev=s.calls.get_nowait()
                    try:box['r']=fn(*a)
                    except Exception as e:box['e']=e
                    ev.set()
                s.ctl.tick();s.tw.step(per)
                st=s.hw.state()
                s.view={'ready':True,**s.ctl.snapshot(),'hardware':st,'last_command':s.last_command,'arm':s.ctl.arm.view({k:v['pos'] for k,v in st['joints'].items()}),'sim':True}
            if s.args.rate>0:   # pace simulated time to wall clock x rate
                lag=(s.tw.d.time-s0)/s.args.rate-(time.monotonic()-t0)
                if lag>0:time.sleep(lag)
                elif lag<-0.5:t0=time.monotonic();s0=s.tw.d.time   # fell behind: do not try to catch up

RT=None
def jpeg(a):b=io.BytesIO();Image.fromarray(a).save(b,'JPEG',quality=88);return b.getvalue()
class Handler(BaseHTTPRequestHandler):
    def log_message(s,*a):pass
    def send(s,code,body,ctype='application/json'):
        if not isinstance(body,bytes):body=json.dumps(body,allow_nan=False,default=float).encode()
        s.send_response(code);s.send_header('Content-Type',ctype);s.send_header('Content-Length',str(len(body)));s.end_headers();s.wfile.write(body)
    def do_GET(s):
        try:
            if s.path=='/':return s.send(200,RT.view)
            if s.path=='/camera':return s.send(200,jpeg(RT.call(RT.tw.images,'head')[0]),'image/jpeg')
            if s.path=='/wrist.jpg':return s.send(200,jpeg(RT.call(RT.tw.images,'wrist')[0]),'image/jpeg')
            if s.path=='/rgbd':
                rgb,D,raw=RT.call(RT.tw.images,'wrist',True)
                mm=np.where(D>=0.12,np.round(D/twin.DEPTH_SCALE*1000),0).astype(np.uint16)
                b=io.BytesIO();np.savez_compressed(b,rgb=rgb,depth=mm,intrinsics=json.dumps({k:v for k,v in twin.INTR.items()}),joints=json.dumps(raw));return s.send(200,b.getvalue(),'application/octet-stream')
            if s.path.startswith('/sim/view'):return s.send(200,jpeg(RT.call(RT.tw.images,'orbit')[0]),'image/jpeg')
            if s.path=='/sim/truth':return s.send(200,RT.tw.truth())
            s.send(404,{'error':'not found'})
        except Exception as e:s.send(500,{'error':repr(e)})
    def do_POST(s):
        try:
            n=int(s.headers.get('Content-Length','0'));c=json.loads(s.rfile.read(n) or b'{}')
            if s.path=='/sim/reset':
                RT.call(RT.reset,c.get('scene',RT.tw.scene),int(c.get('seed',RT.tw.seed)),c.get('error',RT.tw.error),timeout=60);return s.send(200,{'ok':True,**{k:getattr(RT.tw,k) for k in('scene','seed','error')}})
            if not isinstance(c,dict) or not isinstance(c.get('id'),str):raise ValueError('id required')
            RT.cmdq.put_nowait(c);s.send(202,{'id':c['id'],'status':'queued'})
        except Exception as e:s.send(400,{'error':str(e)})

def main():
    global RT
    ap=argparse.ArgumentParser();ap.add_argument('--scene',default='valve');ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--error',default='random',choices=['none','fitted','random']);ap.add_argument('--rate',type=float,default=1.0)
    ap.add_argument('--port',type=int,default=8877);ap.add_argument('--slip',default='nominal',choices=['none','nominal','random','drag']);a=ap.parse_args()
    RT=Runtime(a);srv=ThreadingHTTPServer(('127.0.0.1',a.port),Handler);srv.daemon_threads=True
    threading.Thread(target=srv.serve_forever,daemon=True).start()
    print(f'twin up on http://127.0.0.1:{a.port} scene={a.scene} seed={a.seed} error={a.error} rate={a.rate}',flush=True)
    RT.loop()
if __name__=='__main__':main()
