"""MCP tool handler node: dora-mcp-server tool calls -> controller commands -> CallToolResult replies.

Never touches hardware and never decides on safety: every motion is a normal controller command
(joints / pose / velocity / stop) that core.Controller.submit gates with kin.Arm.check + Hardware.validate_joints,
exactly like ./b over the HTTP gateway. Multi-step tools (goto, gripper close) are sequences of such commands,
one at a time; `stop` pre-empts whatever is running or queued.

Inputs: tick (timer), call (mcp-server tool calls, utf8 JSON {name, arguments} + metadata __dora_call_id),
        state (controller/state), image (camera/image, JPEG bytes)
Outputs: command (to controller command_tools), alive (heartbeat -> controller alive_tools), reply (-> mcp-server)."""
import json,time,os,sys,uuid,base64,io,math
from pathlib import Path
HERE=Path(__file__).resolve().parent
for p in (HERE,HERE.parents[1]):
    if (p/'kin.py').exists():sys.path.insert(0,str(p));break

STEP=350            # ticks per pose segment / gripper step (controller rejects > 400)
STATE_MAX_AGE=1.0
SNAP_DIR=Path(os.environ.get('SNAP_DIR',str(Path.home()/'hub-control'/'snapshots')))

class ToolError(Exception):pass

def text(obj,error=False):
    return {'content':[{'type':'text','text':obj if isinstance(obj,str) else json.dumps(obj,separators=(',',':'))}],'isError':error}

def joints_of(s):return {k:v['pos'] for k,v in s['hardware']['joints'].items()}

class Tools:
    """Pure tool logic. clock injected; send(cmd) emits a controller command; reply(call_id, result) answers."""
    def __init__(self,send,reply,clock=time.monotonic,bot=None):
        self.send=send;self.reply=reply;self.clock=clock;self.bot=bot
        self.state=None;self.state_t=None;self.frame=None;self.frame_t=None
        self.queue=[];self.job=None   # job: dict(gen, call, cmd, deadline)
    # ------------------------------------------------------------------ inputs
    def on_state(self,s):self.state=s;self.state_t=self.clock();self.advance()
    def on_image(self,b):self.frame=b;self.frame_t=self.clock()
    def on_tick(self):self.advance()
    def on_call(self,call_id,req):
        name=req.get('name');args=req.get('arguments') or {}
        try:
            fn=getattr(self,'tool_'+str(name),None)
            if fn is None:raise ToolError('unknown tool '+repr(name))
            r=fn(**args)
        except TypeError as e:return self.reply(call_id,text('bad arguments for %s: %s'%(name,e),True))
        except ToolError as e:return self.reply(call_id,text(str(e),True))
        except Exception as e:return self.reply(call_id,text('%s: %s'%(type(e).__name__,e),True))
        if hasattr(r,'send'):          # generator = motion job, queued
            self.queue.append({'gen':r,'call':call_id,'name':name});self.advance()
        else:self.reply(call_id,r)
    # ------------------------------------------------------------------ job engine
    def fresh(self):
        if self.state is None or self.clock()-self.state_t>STATE_MAX_AGE:raise ToolError('controller state missing/stale (is the controller node running?)')
        return self.state
    def advance(self):
        while True:
            if self.job is None:
                if not self.queue:return
                self.job=self.queue.pop(0);self.step(None)
                continue
            j=self.job;cid=j.get('cmd')
            if cid is None:return
            r=self.result(cid)
            if r is None and self.clock()>j['deadline']:
                self.send({'id':uuid.uuid4().hex,'kind':'stop'});r={'status':'timeout','error':'no result before deadline; stop sent'}
            if r is None:return
            self.step(r)
    def result(self,cid):
        s=self.state
        if s is None:return None
        if cid in (s.get('rejects') or {}):return {'status':'rejected','error':s['rejects'][cid]}
        r=(s.get('results') or {}).get(cid)
        if r and r.get('status')!='running':return dict(r)
        lc=s.get('last_command') or {}
        if lc.get('id')==cid and lc.get('status')=='rejected':return {'status':'rejected','error':lc.get('error')}
        return None
    def step(self,r):
        j=self.job
        try:cmd=j['gen'].send(r)   # send(None) starts a fresh generator
        except StopIteration as e:
            self.job=None;self.reply(j['call'],e.value if isinstance(e.value,dict) and 'content' in e.value else text(e.value));return
        except ToolError as e:
            self.job=None;self.reply(j['call'],text(str(e),True));return
        except Exception as e:
            self.job=None;self.reply(j['call'],text('%s: %s'%(type(e).__name__,e),True));return
        cmd=dict(cmd,id=uuid.uuid4().hex,_received=self.clock())
        j['cmd']=cmd['id'];j['deadline']=self.clock()+float(cmd.get('duration',0))+3.0
        self.send(cmd)
    def abort_all(self,why):
        jobs=([self.job] if self.job else [])+self.queue;self.job=None;self.queue=[]
        for j in jobs:
            try:j['gen'].close()
            except Exception:pass
            self.reply(j['call'],text({'status':'cancelled','reason':why},True))
        return len(jobs)
    # ------------------------------------------------------------------ helpers
    def arm(self):
        import kin
        s=self.fresh();rng=s.get('ranges') or kin.CAL[self.bot or s.get('bot') or 'B']
        return kin.Arm({int(k):v for k,v in rng.items()},bot=self.bot or s.get('bot'))
    def summary(self,s):
        hw=s['hardware'];a=s.get('arm') or {}
        return {'joints':joints_of(s),'tcp':a.get('tcp'),'pitch':a.get('pitch'),'reach':a.get('reach'),
                'wheels':hw.get('wheel_speed'),'active':(s.get('active') or {}).get('kind'),'fault':s.get('fault'),
                'estop':bool((s.get('estop') or {}).get('latched')),'posture':s.get('posture')}
    def run(self,cmd):
        """yield one command; returns the controller result merged with a post-move summary."""
        r=yield cmd
        out={'status':r.get('status')}
        if r.get('error'):out['error']=r['error']
        if r.get('reason'):out['reason']=r['reason']
        return out
    # ------------------------------------------------------------------ tools (read-only)
    def tool_state(self):
        s=self.fresh();e=s.get('estop') or {}
        return text({**self.summary(s),'bot':s.get('bot'),'results_used':s.get('results_n',len(s.get('results') or {})),
                     'last_command':s.get('last_command'),'estop':e,'watchdog_events':s.get('events'),
                     'camera_age_s':None if self.frame_t is None else round(self.clock()-self.frame_t,2),
                     'busy':bool(self.job) or bool(self.queue)})
    def tool_fk(self):
        s=self.fresh();return text({'frame':'arm base (x fwd, z up, m)',**self.arm().view(joints_of(s))})
    def tool_camera_snapshot(self,include_image=True):
        if self.frame is None or self.clock()-self.frame_t>2:raise ToolError('camera stale or missing')
        import numpy as np
        from PIL import Image
        SNAP_DIR.mkdir(parents=True,exist_ok=True)
        path=SNAP_DIR/('%s-%s.jpg'%(self.bot or 'bot',time.strftime('%Y%m%d-%H%M%S')))
        path.write_bytes(self.frame)
        im=Image.open(io.BytesIO(self.frame)).convert('RGB');a=np.asarray(im).astype(int)
        m=(a[...,2]-np.maximum(a[...,0],a[...,1])>45)&(a[...,2]>110)   # purple duck mask (bot.py duck())
        ys,xs=np.nonzero(m)
        info={'path':str(path),'size':list(im.size),'age_s':round(self.clock()-self.frame_t,2),
              'brightness':round(float(a.mean()),1),'blank':bool(a.mean(-1).std()<4),
              'purple_blob':None if len(xs)<200 else {'center_px':[int(np.median(xs)),int(np.median(ys))],'pixels':int(len(xs)),
                             'bbox':[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())]}}
        content=[{'type':'text','text':json.dumps(info,separators=(',',':'))}]
        if include_image:content.append({'type':'image','data':base64.b64encode(self.frame).decode(),'mimeType':'image/jpeg'})
        return {'content':content,'isError':False}
    # ------------------------------------------------------------------ tools (motion)
    def tool_stop(self):
        """pre-empts: cancels the running/queued tool jobs, then the stop command runs at once (queue is empty)
        and the reply waits for the controller to confirm it, so the returned state is post-stop."""
        n=self.abort_all('stop tool')
        def job():
            r=yield {'kind':'stop'}
            return {'status':'stopped' if r.get('status')=='done' else r.get('status'),'cancelled_jobs':n,
                    'wheels_after':self.state['hardware']['wheel_speed'],'active':(self.state.get('active') or {}).get('kind')}
        return job()
    def tool_joints(self,targets=None,delta=None,duration=2.0):
        if not targets and not delta:raise ToolError('give targets (absolute ticks) and/or delta (relative ticks)')
        def job():
            cur=joints_of(self.fresh());tg={str(k):int(v) for k,v in (targets or {}).items()}
            for k,v in (delta or {}).items():tg[str(k)]=cur[str(k)]+int(v)
            r=yield from self.run({'kind':'joints','targets':tg,'duration':duration})
            return {**r,'goal':tg,'after':self.summary(self.state)['joints']}
        return job()
    def tool_base_velocity(self,vx=0.0,vy=0.0,wz=0.0,duration=1.0):
        def job():
            r=yield from self.run({'kind':'velocity','velocity':[vx,vy,wz],'duration':duration})
            return {**r,'wheels_after':self.state['hardware']['wheel_speed']}
        self.fresh();return job()
    def tool_gripper(self,action='open',position=None):
        def job():
            cur=joints_of(self.fresh())['6']
            if action=='set':
                if position is None:raise ToolError('set needs position (raw ticks)')
                return (yield from self.run({'kind':'joints','targets':{'6':int(position)},'duration':2}))
            if action=='open':return (yield from self.run({'kind':'joints','targets':{'6':min(3000,cur+STEP)},'duration':2}))
            if action!='close':raise ToolError('action: open|close|set')
            out=[]   # step <= 350; stop once the jaw stalls on the object (bot.py close())
            for _ in range(4):
                p=joints_of(self.state)['6']
                r=yield from self.run({'kind':'joints','targets':{'6':max(2000,p-STEP)},'duration':1})
                q=joints_of(self.state)['6'];out.append({**r,'from':p,'to':q})
                if r['status']=='rejected' or q>p-150:break
            return {'steps':out}
        return job()
    def tool_goto(self,x,y,z,pitch=None,seconds_per_segment=None):
        """TCP to xyz (m, arm base frame), split into straight-line pose segments of <= 350 ticks/joint
        (same planner as bot.py goto); each segment is a controller 'pose' command (IK + kin gate in the controller)."""
        def job():
            plan=self.plan(x,y,z,pitch,seconds_per_segment)
            out=[]
            for xi,pi,ti in plan:
                cmd={'kind':'pose','xyz':xi,'duration':ti}
                if pi is not None:cmd['pitch']=round(pi,3)
                r=yield from self.run(cmd)
                out.append({**r,'target':xi,'tcp':(self.state.get('arm') or {}).get('tcp')})
                if r['status']!='done':break
            return {'segments':out,'done':len(out)==len(plan) and out[-1]['status']=='done'}
        return job()
    def plan(self,x,y,z,pitch=None,seconds_per_segment=None):
        import numpy as np,kin
        s=self.fresh();a=self.arm();raw=joints_of(s);v=a.view(raw);p0=np.array(v['tcp']);xt=np.array([x,y,z],float)
        plan=None
        for n in range(1,40):
            cur=dict(raw);segs=[]
            try:
                for i in range(1,n+1):
                    pi=None if pitch is None else v['pitch']+(pitch-v['pitch'])*i/n
                    tg=a.ik((p0+(xt-p0)*i/n).tolist(),cur,pi);d=max(abs(tg[k]-cur[k]) for k in tg)
                    if d>STEP:raise ValueError('step')
                    segs.append(((p0+(xt-p0)*i/n).round(4).tolist(),pi,seconds_per_segment or min(3,round(kin.min_duration(d,kin.QD_MAX)*1.15+.1,2))));cur.update(tg)
                plan=segs;break
            except ValueError as e:
                if 'step' not in str(e):raise ToolError('plan: '+str(e))
        if plan is None:raise ToolError('no plan within 40 segments')
        return plan

def main():
    from dora import Node
    import pyarrow as pa
    node=Node();last_alive=0
    def send(cmd):node.send_output('command',pa.array([json.dumps(cmd)]))
    def reply(cid,res):node.send_output('reply',pa.array([json.dumps(res)]),{'__dora_call_id':cid})
    t=Tools(send,reply,bot=os.environ.get('BOT'))
    for ev in node:
        if ev['type']=='STOP':break
        if ev['type']=='INPUT':
            i=ev['id']
            if i=='state':t.on_state(json.loads(ev['value'].to_numpy().tobytes()))
            elif i=='image':t.on_image(ev['value'].to_numpy().tobytes())
            elif i=='call':
                md=ev.get('metadata') or {};cid=md.get('__dora_call_id') or (md.get('parameters') or {}).get('__dora_call_id')
                req=json.loads(''.join(x for x in ev['value'].to_pylist() if x))
                t.on_call(cid,req)
            else:t.on_tick()
        now=time.monotonic()
        if now-last_alive>=0.1:node.send_output('alive',pa.array([1],type=pa.uint8()));last_alive=now
if __name__=='__main__':main()
