"""react_move: a RoboWild-style baseline (xlang-ai/RoboWild default evaluation, profile react_move): a VLM drives the
robot directly. No skills, no skill memory, no world model, no perception pipeline. Each turn it sees RGB images only
(wrist camera + the over-the-shoulder 'head' view, no depth) and makes ONE tool call:

  move_robot  absolute grasp-point pose in the arm base frame (position m, tool pitch rad, wrist roll rad) and/or a
              gripper command (0 open .. 1 closed, acts after arrival) and/or a small relative base move; executed by our
              IK (motion.Motion.solve) and joint-space motion through the controller gate; returns the robot state the
              robot itself measures (forward kinematics of its encoders, jaw ticks, stall = holding) and new images.
  done        ends the episode; 'success' = the model's own claim (scored against the twin's truth for false claims).

As in RoboWild's harness: one tool call per turn, at most 2 nudges when the model makes none, only the last
IMAGE_HISTORY observations keep their images (older ones keep their text). Call limit: MAX_CALLS model calls per
episode (default 100). Selected by the suite path 'react' only (evalsuite/paths.py); nothing else imports this."""
import json,math,os,time
import numpy as np
from geom import GRIPPER,FLOOR_Z
from motion import Motion,Stall
from env import Rejected
import llm

MAX_CALLS=int(os.environ.get('DORA_REACT_CALLS','100'))
IMAGE_HISTORY=int(os.environ.get('DORA_REACT_IMAGES','2'))
BASE_MAX=0.15   # m per call, relative base move

SYSTEM="""You control a small mobile robot arm (SO-101: 5 joints, a parallel gripper with one moving jaw, on an omni-wheel
base) in a simulated room. You act through tool calls only. Emit exactly one tool call per turn.

Frame: the arm base frame, +x forward, +y left, +z up, metres and radians. The floor is at z = {floor:.3f} m. The arm
reaches roughly 0.12-0.40 m from the base axis; the base does not move unless you ask for it (move_robot base).

The pose you command is the GRASP POINT (between the finger pads) plus the tool pitch: pitch 0 = fingers pointing
forward horizontally, pitch +1.57 = fingers pointing straight down (useful range about -0.2 .. 1.55). roll = wrist
rotation about the fingers' axis (radians, 0 = jaws closing roughly along y). The arm has only 5 joints, so not every
pitch/roll is reachable at every point: an unreachable pose is refused and the arm does not move.
gripper: 0 = fully open (about 6 cm), 1 = closed; it acts after the arm arrives. A gripper-only call opens/closes in place.
Motions go joint by joint in a straight joint-space path and do NOT avoid obstacles: split risky motions (approach
from above or from in front, then descend; lift before moving sideways).

Cameras (RGB only, no depth; images top-left pixel origin):
 - wrist: on the gripper, looking along the fingers (the fingers themselves are not visible); 848x480, fx=fy=461 px,
   centre (428, 241). Its pose in the arm frame is reported with every result.
 - head: a third-person view that moves with the robot base, looking back at the arm and the work area from the
   front-left, slightly above (the yellow arm is the robot).
The robot's own joint encoders have calibration error: reported poses can be off by 2-4 cm from where the hand really is;
trust the images for contact.

Think briefly before each call and say what you expect; compare with the result. Write down measurements you still
need. Call done when the task is complete, or when it cannot be completed. done(success) is your own judgement of
whether the task is complete. You have at most {calls} calls in total."""

TOOLS=[
 {'name':'move_robot','description':'Move the arm (absolute grasp-point pose in the arm base frame) and/or the gripper and/or the base (relative). '
   'Omitted fields keep their current value. Returns whether it moved, the measured robot state and new images.',
  'input_schema':{'type':'object','properties':{
     'position':{'type':'array','items':{'type':'number'},'description':'[x, y, z] of the grasp point, metres, arm base frame'},
     'pitch':{'type':'number','description':'tool pitch, rad (0 forward, +1.57 straight down)'},
     'roll':{'type':'number','description':'wrist roll, rad'},
     'gripper':{'type':'number','description':'0 open .. 1 closed, applied after arriving'},
     'base':{'type':'array','items':{'type':'number'},'description':f'[dx, dy] relative base move in metres (each |d| <= {BASE_MAX}), done before the arm moves'}}}},
 {'name':'done','description':'Finish this episode.',
  'input_schema':{'type':'object','properties':{'success':{'type':'boolean','description':'is the task complete?'},
     'note':{'type':'string'}},'required':['success']}},
]

class React:
    def __init__(s,env,model,log=print):
        s.env=env;s.m=model;s.mo=Motion(env,model);s.log=log;s.arm=model.arm
    # ------------------------------------------------------------------ robot side
    def state(s):
        raw=s.env.raw();p,R=s.m.tcp(raw);g=p+R@GRIPPER['grasp'];a=R@GRIPPER['approach_axis']
        c,Rc=s.m.cam(raw);q=s.arm.q(raw)
        jaw=raw['6'];op=(jaw-GRIPPER['empty'])/(GRIPPER['open']-GRIPPER['empty'])
        return {'grasp_point':[round(float(x),3) for x in g],'pitch':round(math.asin(max(-1,min(1,-float(a[2])))),3),'roll':round(float(q[4]),3),
                'gripper_opening':round(float(max(0,min(1,op))),2),'holding':bool(s.mo.holding()),
                'wrist_camera':{'position':[round(float(x),3) for x in c],'looking_along':[round(float(x),3) for x in Rc[:,2]],
                                'image_right':[round(float(x),3) for x in Rc[:,0]],'image_down':[round(float(x),3) for x in Rc[:,1]]}}
    def images(s):
        w=s.env.frame().rgb;h=s.env.view()
        sv=os.environ.get('DORA_REACT_SAVE')   # debug/figures: every observation's images
        if sv:
            from PIL import Image;os.makedirs(sv,exist_ok=True);s._n=getattr(s,'_n',0)+1
            Image.fromarray(w).save(f'{sv}/{s._n:03d}w.jpg');Image.fromarray(h).save(f'{sv}/{s._n:03d}h.jpg')
        return [{'type':'text','text':'wrist camera:'},llm.image_block(w),{'type':'text','text':'head camera:'},llm.image_block(h)]
    def move(s,a):
        out={'moved':False}
        s.mo.lease(90)   # sim time is frozen while the model thinks; the lease only covers this call's motion
        try:
            b=a.get('base')
            if b:
                dx,dy=[float(x) for x in (list(b)+[0,0])[:2]]
                if max(abs(dx),abs(dy))>BASE_MAX+1e-9:return dict(out,failure=f'base move limited to {BASE_MAX} m per call')
                d=math.hypot(dx,dy)
                if d>1e-3:s.mo.base(0.04*dx/d,0.04*dy/d,0,d/0.04);s.env.wait(0.3);out['moved']=True
            if any(k in a for k in ('position','pitch','roll')):
                st=s.state();raw=s.env.raw()
                pos=np.asarray(a.get('position',st['grasp_point']),float)
                if pos.shape!=(3,):return dict(out,failure='position must be [x, y, z]')
                pitch=float(a.get('pitch',st['pitch']))
                roll=None
                if 'roll' in a:
                    q=s.arm.q(raw);q[4]=float(a['roll']);roll=s.arm.raw(q)['5'];lo,hi=s.arm.rng['5']
                    if not lo<=roll<=hi:return dict(out,failure=f'roll outside the wrist range')
                try:tg=s.mo.solve(pos,pitch,roll=roll)
                except ValueError as e:return dict(out,failure=f'unreachable: {e}')
                s.mo.joints(tg,'react');out['moved']=True
            if 'gripper' in a:
                g=float(a['gripper'])
                if not 0<=g<=1:return dict(out,failure='gripper must be in [0, 1]')
                if g>=0.95:s.mo.close()
                else:s.mo.gripper(int(round(GRIPPER['open']-g*(GRIPPER['open']-GRIPPER['empty']))))
                out['moved']=True
        except Stall as e:out.update(failure=f'stopped: {e}',moved=True)
        except Rejected as e:out.update(failure=f'controller refused: {str(e)[:120]}')
        except TimeoutError as e:out.update(failure=f'command timed out: {e}')
        return out
    # ------------------------------------------------------------------ agent loop
    def episode(s,task,attempts=None):
        T0=time.time();sim0=s.env.clock()
        rec={'task':task,'path':['react'],'attempts':[],'llm_calls':0,'llm_s':0.0,'wm_rollouts':0,'wm_s':0.0,'moves':0,'move_fail':0,'claim':None,'end':None,'turns':[]}
        s.rec=rec   # the worker reads it back when a suite limit (LimitHit) ends the episode inside a move
        s.mo.lease(90)
        system=SYSTEM.format(floor=FLOOR_Z,calls=MAX_CALLS)
        msgs=[{'role':'user','content':[{'type':'text','text':f'Task: {task}\n\nRobot state: {json.dumps(s.state())}\n\nInitial images:'}]+s.images()}]
        nudges=0
        while True:
            if rec['llm_calls']>=MAX_CALLS:rec['end']='call_limit';break
            _elide(msgs)
            t=time.time()
            try:r=llm.messages(msgs,system=system,tools=TOOLS,max_tokens=int(os.environ.get('DORA_REACT_MAXTOK','4096')))
            except Exception as e:
                rec['llm_calls']+=1;rec['end']='llm_error';rec['llm_error']=repr(e)[:200];s.log('  llm error',repr(e)[:200]);break
            dt=time.time()-t;rec['llm_calls']+=1;rec['llm_s']+=dt
            content=[b for b in r.get('content',[]) if b.get('type') in('text','tool_use')]
            msgs.append({'role':'assistant','content':content or [{'type':'text','text':'(no answer)'}]})
            calls=[b for b in content if b['type']=='tool_use'];text=' '.join(b.get('text','') for b in content if b['type']=='text').strip()
            if not calls:
                s.log(f"  [{rec['llm_calls']}] {dt:.1f}s no tool call (stop {r.get('stop_reason')}): {text[:300]!r}")
                if nudges>=2:rec['end']='no_tool_call';break
                nudges+=1;msgs.append({'role':'user','content':[{'type':'text','text':'Make exactly one tool call (move_robot or done).'}]});continue
            c=calls[0];res=[];nudges=0   # at most 2 nudges in a row (a reply cut at max_tokens has no call)
            for extra in calls[1:]:res.append({'type':'tool_result','tool_use_id':extra['id'],'content':'Not executed: exactly one tool call per turn is accepted.'})
            inp=c.get('input') or {}
            s.log(f"  [{rec['llm_calls']}] {dt:.1f}s {c['name']} {json.dumps(inp)[:200]} | {text[:200]}")
            turn={'i':rec['llm_calls'],'s':round(dt,2),'tool':c['name'],'input':inp}
            if c['name']=='done':
                rec['claim']=bool(inp.get('success',False));rec['end']='done';rec['done_note']=str(inp.get('note',''))[:300];rec['turns'].append(turn);break
            if c['name']!='move_robot':
                res.insert(0,{'type':'tool_result','tool_use_id':c['id'],'content':f"unknown tool {c['name']}",'is_error':True})
                msgs.append({'role':'user','content':res});continue
            sim1=s.env.clock();out=s.move(inp);rec['moves']+=1;rec['move_fail']+=0 if out['moved'] and 'failure' not in out else 1
            out.update(robot_state=s.state(),sim_s=round(s.env.clock()-sim1,1),calls_left=MAX_CALLS-rec['llm_calls'])
            turn.update(out={k:out[k] for k in ('moved','failure') if k in out});rec['turns'].append(turn)
            s.log('     ->',json.dumps({k:out[k] for k in ('moved','failure','sim_s') if k in out}),'grasp',out['robot_state']['grasp_point'],'hold',out['robot_state']['holding'])
            res.insert(0,{'type':'tool_result','tool_use_id':c['id'],'content':json.dumps(out)})
            msgs.append({'role':'user','content':res+[{'type':'text','text':'Images returned by move_robot.'}]+s.images()})
        rec['attempts']=[{'ok':bool(rec['claim']),'err':None,'evidence':f"end {rec['end']}: {rec.get('done_note','')}"}]
        rec['ok']=bool(rec['claim']);rec.update(sim_s=round(s.env.clock()-sim0,1),wall_s=round(time.time()-T0,1),llm_s=round(rec['llm_s'],1))
        return rec

def _elide(msgs):
    """keep images only in the last IMAGE_HISTORY user messages that carry images (RoboWild _elide_old_images)"""
    seen=0
    for m in reversed(msgs):
        if m['role']!='user' or not any(b.get('type')=='image' for b in m['content']):continue
        seen+=1
        if seen>IMAGE_HISTORY:
            m['content']=[b for b in m['content'] if b.get('type')!='image']+[{'type':'text','text':'[The images of this observation were dropped to bound context. Use the latest attached observation.]'}]
