"""handle_grasp: the newbot stack on the twin of A (sim/newbot_twin.py + dora_grasp.py, unchanged) for ONE contact attempt.
Each episode is its own twin process on its own port and home directory, so episodes can run side by side. The twin
paces physics to the wall clock, so an episode takes minutes of real time. Scoring = judge.py truth rule: both fingers
touch the handle at the 'closed' key frame (median over the twin's truth samples within 0.5 s)."""
import os,sys,json,time,signal,subprocess,shutil,urllib.request
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
PY=sys.executable

def _truth(port):return json.loads(urllib.request.urlopen(f'http://127.0.0.1:{port}/truth',timeout=5).read())

def layout(seed):
    r=np.random.default_rng(seed+555)
    return (0.39+r.uniform(-.025,.025),0.055+r.uniform(-.02,.02),np.pi+r.uniform(-.2,.2))

def run_newbot(job):
    from evalsuite import tasks as T
    seed,error=job['seed'],job['error'];port=int(job.get('port',8890+10+seed%40));lim=T.TASKS['handle_grasp']['limits']['wall_s']
    home=Path(job['out']).resolve().parent/f'newbot_{job["split"]}_{seed}';shutil.rmtree(home,ignore_errors=True);(home/'dora-loop').mkdir(parents=True)
    v=(0.39,0.055,np.pi) if job.get('fixed_layout') else layout(seed);t0=time.time();procs=[]
    env=dict(os.environ,HOME=str(home),DORA_TMP=str(home/'tmp'),DORA_SNAP_PORT=str(port),PYTHONUNBUFFERED='1')
    env.pop('DORA_GEOM',None)   # the twin writes its own calibration file and sets it itself; only dora_grasp.py gets it from us
    genv=dict(env,DORA_GEOM=str(home/'rkin_geom_twin.json'))
    try:
        tw=subprocess.Popen([PY,str(ROOT.parent/'sim'/'newbot_twin.py'),'--home',str(home),'--error',error,'--seed',str(seed),'--valve',','.join(f'{x:.4f}' for x in v),'--port',str(port)],
                            stdout=open(home/'twin.log','w'),stderr=subprocess.STDOUT,cwd=ROOT,env=env);procs.append(tw)
        for _ in range(90):
            try:_truth(port);break
            except Exception:time.sleep(1)
        else:return _row(job,False,False,'crash',{'why':'twin did not start'},t0)
        for _ in range(90):
            if (home/'tmp'/'dora_motion_state.json').exists():break
            time.sleep(1)
        D=home/'dora-loop';(D/'ALLOW_DESCEND').touch();(D/'CONTACT_BUDGET').write_text('1');(D/'DESC').write_text('0.030')
        tr=_truth(port);c=np.array(tr['handle_center']);a=np.array(tr['handle_axis']);a=a if a[0]<0 else -a
        p=c+a*(0.075-0.03);p[2]=c[2]+0.004;p[:2]+=np.random.default_rng(seed+99).normal(0,0.01,2)   # prior like the real hand-given one + 1 cm noise
        gp=subprocess.Popen([PY,str(ROOT/'tools'/'newbot'/'robot'/'dora_grasp.py'),'A','prior='+','.join(f'{x:.3f}' for x in p),'cooldown=20'],
                            stdout=open(home/'grasp.out','w'),stderr=subprocess.STDOUT,cwd=ROOT,env=genv);procs.append(gp)
        log=D/'grasp.log';rec=None
        while time.time()-t0<lim:
            if log.exists():
                for l in log.read_text().splitlines():
                    try:e=json.loads(l)
                    except ValueError:continue
                    if e.get('ev')=='episode':rec=e
            if rec:break
            if gp.poll() is not None or tw.poll() is not None:break
            time.sleep(2)
        (D/'STOP_GRASP').touch()
        if rec is None:return _row(job,False,False,'timeout' if time.time()-t0>=lim else 'no_episode',{'events':_events(log)},t0)
        time.sleep(1)   # last truth samples
        ok,info=_score(home,port,rec)
        try:info['cam_hits']=_truth(port).get('cam_hits')   # where the wrist camera case touched something (mm, sim t)
        except Exception:pass
        claim=rec.get('outcome')=='success';fail=None
        if not ok:
            f=rec.get('failure');ev=_events(log)
            fail='unreachable' if 'unreachable' in ev else 'not_found' if f=='not_found' or 'lever_not_found' in ev else 'miss' if f=='miss' else f'abort:{f}'
            if claim:fail='false_claim'
        info.update(outcome=rec.get('outcome'),failure=rec.get('failure'),events=_events(log)[-6:],layout=[round(float(x),3) for x in v])
        return _row(job,ok,claim,fail,info,t0)
    finally:
        for pr in procs:
            if pr.poll() is None:
                pr.terminate()
                try:pr.wait(8)
                except Exception:pr.kill()

def _events(log):
    out=[]
    if Path(log).exists():
        for l in Path(log).read_text().splitlines():
            try:out.append(json.loads(l).get('ev'))
            except ValueError:pass
    return out

def _score(home,port,rec):
    tl=[json.loads(l) for l in (home/'dora-loop'/'twin_truth.jsonl').read_text().splitlines() if l.strip()]
    p=Path(rec['path']) if rec.get('path') else None
    if not p or not p.exists():return False,{'why':'no episode file'}
    z=np.load(p,allow_pickle=True);names=json.loads(str(z['key_names']))
    if 'closed' not in names:return False,{'why':'never closed on anything'}
    tc=float(json.loads(str(z['key_info']))[names.index('closed')]['t']);tt=np.array([r['t'] for r in tl])
    near=[tl[i] for i in np.nonzero(np.abs(tt-tc)<=0.5)[0]]
    if not near:return False,{'why':'no truth near the close'}
    held=sum(r['held'] for r in near)*2>len(near)
    return bool(held),{'held_frac':round(sum(r['held'] for r in near)/len(near),2),'finger_gap_cm':round(float(np.median([r['finger_centre_dist'] for r in near]))*100,1)}

def _row(job,ok,claim,fail,info,t0):
    w=round(time.time()-t0,1)
    return dict(task='handle_grasp',path=job['path'],seed=job['seed'],error=job['error'],ok=bool(ok),claim=bool(claim),info=info,route=['native'],n_attempts=1,
                llm_calls=0,llm_ok=0,llm_s=0,wm_rollouts=0,wm_s=0,sim_s=None,wall_s=w,limit=None,cmds=None,errs=[],evidence=[],failure=None if ok else fail)
