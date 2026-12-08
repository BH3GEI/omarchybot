"""find_avoid: the harness's survey/perception/memory/world-model/LLM parts applied to base navigation.

episode: survey (wrist views) -> pick the target segment (LLM, or the stored descriptor) -> obstacle map from the survey's
point cloud -> candidate routes (navcore: translate around obstacles, then turn in place to face the target) ->
[wm: imagine each route in a belief scene built from the same point cloud, take the first without a collision] -> drive
-> survey again and check by perception that the target is within reach. A failed check (or a target not found) starts
the next attempt from the new view (re-planned, smaller margin; a search turn when the target was not seen).
The simulator's truth is read only by worker.py, afterwards."""
import sys,json,time,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
from evalsuite import tasks as T,paths as P,navcore as N
from evalsuite.envwrap import SuiteEnv,LimitHit

NEAR_BIAS=float(__import__('os').environ.get('DORA_NAV_BIAS','0.035'))   # m: the target seen up close reads this much further than it is (find_avoid: seen 21-22 cm, truth 14.4-15.0); stop and claim this much further out
CLAIM_X=(0.16+NEAR_BIAS,0.26+NEAR_BIAS);CLAIM_Y=0.05
STAND=N.STAND+NEAR_BIAS   # the scene generator keeps navcore.STAND (layout acceptance must not depend on this)
TARGET_COLOR='purple'
SYSTEM="""You see wrist-camera views from a small mobile robot, with numbered coloured outlines (segments) and a table of them.
Pick the one segment that is the object the task asks for. The same object may appear as several segments (different views);
choose the segment that sits best on the object itself. Answer with ONE JSON object: {"target": "<segment id>", "why": "<short>"}"""

def pick_llm(task,views,table):
    import llm,agent
    content=agent._views(views)+[{'type':'text','text':f'Segments:\n{table}\n\nTask: {task}\nWhich segment is the object to drive up to? Return the JSON.'}]
    for k in range(2):
        txt=llm.chat(content,system=SYSTEM,max_tokens=3000)
        try:p=llm.json_from(txt);return str(p['target'])
        except (ValueError,KeyError):
            content=content+[{'type':'text','text':'Reply with the JSON object only.'}]
    return None

def obstacle_points(segs,planes,exclude_xy,ground=None):
    """points >4.5 cm above the measured floor, not near the target (arm frame, xy)"""
    fl=planes[0] if planes else -0.23
    # floor remnants (segments metres wide) are not obstacles; points at x < 0.19 m are the robot's own deck/arm in the views
    segs=[g for g in segs if max(g['ext_cm'][:2])<80]
    pts=np.vstack([np.asarray(g['P']) for g in segs]) if segs else np.zeros((0,3))
    pts=pts[(pts[:,2]>fl+0.045)&(pts[:,0]>0.19)][:,:2]
    if len(pts) and exclude_xy is not None:pts=pts[np.linalg.norm(pts-np.asarray(exclude_xy),axis=1)>0.07]
    # keep cells with support (a few points) to drop depth speckle
    if len(pts):
        k,inv,cnt=np.unique(np.round(pts/0.03).astype(int),axis=0,return_inverse=True,return_counts=True)
        pts=pts[cnt[inv]>=3]
    return pts

def belief_xml(pts):
    import twin
    boxes=''.join(f'<geom type="box" size="0.012 0.012 0.06" pos="{x:.3f} {y:.3f} {0.06:.3f}" class="obst" rgba="0.5 0.5 0.55 1"/>' for x,y in np.unique(np.round(pts/0.02)*0.02,axis=0)[:600])
    return twin.build('empty',0,extra=[f'<body name="obst_belief" pos="0 0 0">{boxes}</body>'] if len(pts) else [])

def drive(env,sk,cmds,log=print):
    sk.rest();sk.mo.lease(90)
    for vx,vy,wz,t in cmds:
        while t>0.05:
            d=min(3.0,t);env.send({'kind':'velocity','velocity':[vx,vy,wz],'duration':d});t-=d
        env.wait(0.2)

def imagine_route(pts,cmds):
    """run the drive in a belief scene; returns (collided, wall_s)"""
    t=time.time();env=SuiteEnv('empty',0,'none',xml=belief_xml(pts),render=False)
    try:
        class _S:pass
        sk=_S();sk.rest=lambda:None;sk.mo=_S();sk.mo.lease=lambda s=90:None
        drive(env,sk,cmds)
    except Exception:pass
    return bool(env.hits),round(time.time()-t,1)

FINE=__import__('os').environ.get('DORA_NAV_FINE','1') not in ('0','off','')
FINE_R=0.15   # m: a target seen further than this from where the drive should have put it is not the same one (or a search is needed)
def fine(env,sk,h,tseg,log=print):
    """part of the same attempt: look again after the drive and, when the target (same colour, near where the drive
    should have put it) is outside the claim region, translate once at the current heading so it sits at STAND, 0.
    The drive's yaw slip leaves the target 6-11 cm to the side (find_avoid memory, held-out 1000-1019)."""
    views,segs,planes=h.survey();fam=tseg['color'].split('-')[0];want=np.array([STAND,0.0])
    near=[s for s in segs if s['color'].split('-')[0]==fam and np.linalg.norm(np.asarray(s['ctr'][:2])-want)<FINE_R]
    if not near:log('  fine: target not seen near the goal');return
    best=min(near,key=lambda s:np.linalg.norm(np.asarray(s['ctr'][:2])-want))
    same=[s for s in near if np.linalg.norm(np.subtract(s['ctr'][:2],best['ctr'][:2]))<0.12]
    w=np.array([s['n'] for s in same],float);txy=(np.array([s['ctr'][:2] for s in same])*w[:,None]).sum(0)/w.sum()
    if CLAIM_X[0]+0.02<=txy[0]<=CLAIM_X[1]-0.02 and abs(txy[1])<=CLAIM_Y-0.02:log(f'  fine: target at x {txy[0]*100:.0f}, y {txy[1]*100:.0f} cm, no correction');return
    plans=N.plan(obstacle_points(segs,planes,txy),txy,margin=0.02,psis=[0.0],stand=STAND)
    if not plans:log('  fine: no clear translation');return
    log(f'  fine: target at x {txy[0]*100:.0f}, y {txy[1]*100:.0f} cm, translate {np.round(plans[0]["goal"],2).tolist()}')
    drive(env,sk,N.commands(plans[0]['waypoints'],0.0,0.0))

def run_nav(job):
    import worldmodel as wmm
    from router import Harness,Memory,desc,desc_dist
    from llm import STATS
    from evalsuite.worker import LibMemory,library,save_plan,classify
    import perception as pc
    task,path,seed,error=job['task'],job['path'],job['seed'],job['error'];spec=T.TASKS[task];cfg=P.PATHS[path];lim=spec['limits']
    log=lambda *a:print(*a,flush=True)
    env=SuiteEnv(T.scene_of(task),seed,error,limits=lim);t0=env.truth()
    mem=None
    if cfg['library']:
        lib=library(task)
        if lib is None:raise SystemExit(f'no descriptor library for {task}: run  suite.py teach {task}')
        mem=LibMemory(lib,spec['text'],False)
    teach=None
    if job.get('teach'):
        import tempfile;teach=Memory(str(Path(tempfile.mkdtemp())/'m.json'))
    h=Harness(env,None,None,log=log,use_wm=False);sk=h.sk
    rec=dict(task=spec['text'],path=[],attempts=[],llm_calls=0,llm_s=0.0,wm_rollouts=0,wm_s=0.0,ok=False);llm0=STATS['calls'];w0=time.time();crash=None
    attempts=min(cfg['attempts'],lim['attempts']);search=[30,-60,30]
    try:
        for k in range(attempts+1):          # the last pass only verifies
            views,segs,planes=h.survey()
            tseg=None
            if cfg['library']:
                got=mem.get(spec['text'],segs)
                if got:
                    tseg=next((x for x in segs if x['id']==got[0]['target']),None)
                    if 'memory' not in rec['path']:rec['path'].append('memory')
            elif rec.get('last_desc') is not None:      # LLM path, after its first pick: find the same thing again by descriptor
                best=min(segs,key=lambda x:desc_dist(rec['last_desc'],desc(x)),default=None)
                if best is not None and desc_dist(rec['last_desc'],desc(best))<=1.0:tseg=best
            elif rec['llm_calls']<cfg['llm']:
                rec['llm_calls']+=1;t=time.time()
                try:tid=pick_llm(spec['text'],views,pc.describe(segs));tseg=next((x for x in segs if x['id']==tid),None)
                except Exception as e:log('  llm failed',repr(e)[:150])
                rec['llm_s']+=time.time()-t
                if 'agent' not in rec['path']:rec['path'].append('agent')
            if tseg is None:
                att={'ok':False,'err':{'what':'target_lost'},'evidence':'target not found in the survey'}
                rec['attempts'].append(att);log('  target not found')
                if k>=attempts:break
                rec['path'].append('retry');drive(env,sk,N.commands([[0,0],[0,0]],0,math.radians(search[min(k,2)])));continue
            rec['last_desc']=desc(tseg)
            # same object seen as several segments: fuse by colour family within 12 cm
            same=[s for s in segs if s['color'].split('-')[0]==tseg['color'].split('-')[0] and np.linalg.norm(np.subtract(s['ctr'][:2],tseg['ctr'][:2]))<0.12]
            w=np.array([s['n'] for s in same],float);txy=(np.array([s['ctr'][:2] for s in same])*w[:,None]).sum(0)/w.sum()
            inreach=CLAIM_X[0]<=txy[0]<=CLAIM_X[1] and abs(txy[1])<=CLAIM_Y
            if k>0:rec['attempts'][-1].update(ok=bool(inreach),evidence=f'after the drive the target is seen at x {txy[0]*100:.0f}, y {txy[1]*100:.0f} cm')
            if inreach:
                rec['ok']=True
                if teach is not None:teach.put(spec['text'],{'target':tseg['id'],'steps':[]},tseg,None)
                break
            if k>=attempts:break
            pts=obstacle_points(segs,planes,txy)
            margin=[0.035,0.02,0.01][min(k,2)]
            plans=N.plan(pts,txy,margin=margin,stand=STAND)
            if not plans:
                rec['attempts'].append({'ok':False,'err':{'what':'no_route'},'evidence':f'no route with margin {margin}'});log('  no route');continue
            chosen=plans[0]
            if cfg['wm']:
                rec['path'].append('wm') if 'wm' not in rec['path'] else None
                for cand in plans[:3]:
                    coll,ws=imagine_route(pts,N.commands(cand['waypoints'],0.0,cand['psi']));rec['wm_rollouts']+=1;rec['wm_s']+=ws
                    log(f"  imagined route psi {math.degrees(cand['psi']):+.0f}: {'collision' if coll else 'clear'}")
                    if not coll:chosen=cand;break
            elif k>0:rec['path'].append('retry')
            cmds=N.commands(chosen['waypoints'],0.0,chosen['psi']);log(f"  drive psi {math.degrees(chosen['psi']):+.0f} goal {np.round(chosen['goal'],2).tolist()} ({len(cmds)} legs)")
            err=None
            try:drive(env,sk,cmds)
            except LimitHit:raise
            except Exception as e:err={'what':'rejected' if 'Rejected' in type(e).__name__ else 'exception','detail':repr(e)[:150]}
            rec['attempts'].append({'ok':False,'err':err,'evidence':'driven','driven':True,'variant':{'psi':chosen['psi']}})
            if FINE and err is None:fine(env,sk,h,tseg,log)
    except LimitHit:pass
    except Exception as e:
        import traceback;traceback.print_exc();crash=repr(e)[:300]
    try:env.hit=None;env.limits={};env.wait(1.0)
    except BaseException:pass
    t1=env.truth();check,fail=T.CHECKS[task];ok,info=check(t0,t1,{'hits':env.hits})
    if teach is not None and ok and teach.d:save_plan(task,teach.d)
    row=dict(task=task,path=path,seed=seed,error=error,ok=bool(ok),claim=bool(rec['ok']),info=info,route=rec['path'],n_attempts=len([a for a in rec['attempts'] if a.get('driven')]),
             llm_calls=rec['llm_calls'],llm_ok=STATS['calls']-llm0,llm_s=round(rec['llm_s'],1),wm_rollouts=rec['wm_rollouts'],wm_s=round(rec['wm_s'],1),sim_s=round(env.clock()-env.t_start,1),
             wall_s=round(time.time()-w0,1),limit=env.hit,cmds=env.cmds,errs=[(a.get('err') or {}).get('what') for a in rec['attempts']],evidence=[a.get('evidence') for a in rec['attempts']][-1:])
    base=fail(t0,t1,{'hits':env.hits},info)
    if not ok:
        if crash:f='crash'
        elif env.hit:f=env.hit
        elif not any(a.get('driven') for a in rec['attempts']):
            e=row['errs'][-1] if row['errs'] else None
            f='llm_error' if row['llm_calls']>row['llm_ok'] and cfg['llm'] else 'no_route' if e=='no_route' else 'not_found'
        elif base=='out_of_reach' and info['duck_arm_cm'][0]<0:f='wrong_target'
        else:f=base
        if rec['ok'] and f in('out_of_reach',):f='false_claim'
        row['failure']=f
    else:row['failure']=None
    if crash:row['crash']=crash
    return row
