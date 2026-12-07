"""Follow-up 3 DIAGNOSTIC (twin ground truth; never part of the robot pipeline). Runs episode3 (config D unless --kw
overrides) on TRAINING seeds and records, per grasp call: the stage at which it ended, the servo corrections, and for
every gateway joints command the true valve angle and which arm bodies touch the valve (lever / body).
Output: phase3/out/fu3/<tag>.jsonl (the episode record plus 'trace').
  sim/.venv/bin/python phase3/followup3/diag_first.py --seeds 62000-62047 --error-sd 0.06 --tag diag_sd06"""
import sys,json,math,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path[:0]=[str(HERE),str(HERE.parent/'followup2'),str(HERE.parent),str(HERE.parent/'followup')]
import numpy as np
D={"measure_turn":True,"range_regrasp":True,"lag_comp":True,"overcmd":15,"regrasp_frac":0.65,"max_near_shift":0.02}

def _work(args):
    seed,sd,kw,epmod=args
    import warnings;warnings.filterwarnings('ignore')
    sys.path[:0]=[str(HERE),str(HERE.parent/'followup2'),str(HERE.parent),str(HERE.parent/'followup')]
    import importlib,kp as K,approach as A,motion as MO,env as EN,skills2 as S2
    E=importlib.import_module(epmod)
    trace=[];cur=dict(label='',env=None,g=0)
    def contacts(env):
        tw=env.tw;m,d=tw.m,tw.d;vb={m.body('valve_lever').id,m.body('valve_body').id};out=set()
        for c in d.contact[:d.ncon]:
            b1,b2=m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2]
            for x,y in ((b1,b2),(b2,b1)):
                if x in vb and y not in vb and m.body(y).name not in('world','A','pipe'):out.add(m.body(x).name[6:]+':'+m.body(y).name.replace('_so101_v1_link','').replace('_link',''))
        return sorted(out)
    oj=MO.Motion.joints
    def joints(self,tg,label='',tol=60):
        cur['env']=self.env;v0=self.env.truth()['valve_deg']
        err=None
        try:r=oj(self,tg,label,tol);exc=None
        except Exception as e:exc=type(e).__name__+':'+str(e)[:60];r=None;err=e
        v1=self.env.truth()['valve_deg'];cs=contacts(self.env)
        if abs(v1-v0)>0.3 or cs or exc:trace.append(dict(ev='cmd',g=cur['g'],label=label,v0=round(v0,1),v1=round(v1,1),c=cs,exc=exc))
        if err is not None:raise err
        return r
    MO.Motion.joints=joints
    import skills3 as S3
    def wrap(og):
      def grasp(self,ref,approach='top',offset=0.0,*a,**k):
        cur['g']+=1
        trace.append(dict(ev='grasp',g=cur['g'],approach=approach if isinstance(approach,str) else round(float(approach),2),observe=k.get('observe',True),valve=round(self.env.truth()['valve_deg'],1)))
        try:
            seg=og(self,ref,approach,offset,*a,**k);trace.append(dict(ev='grasp_end',g=cur['g'],res='holding',jaw=int(self.state.get('jaw',0)),reg_mm=round(float(np.linalg.norm(self.state['reg']))*1000,1),valve=round(self.env.truth()['valve_deg'],1)));return seg
        except Exception as e:
            info=getattr(e,'info',{});trace.append(dict(ev='grasp_end',g=cur['g'],res=info.get('what',type(e).__name__),stage=info.get('stage'),detail=str(info.get('detail',''))[:80],jaw=info.get('jaw'),valve=round(self.env.truth()['valve_deg'],1)));raise
      return grasp
    S2.Skills2.grasp=wrap(S2.Skills2.grasp);S3.Skills3.grasp=wrap(S3.Skills3.grasp)
    ol=S2.Skills2.__init__
    def init(self,*a,**k):
        ol(self,*a,**k);lg=self.log
        def log(*x):
            s=' '.join(map(str,x))
            if 'servo @' in s or 'grasp ' in s[:9] or 'backed out' in s:trace.append(dict(ev='log',g=cur['g'],s=s.strip()[:120]))
            return lg(*x)
        self.log=log
    S2.Skills2.__init__=init
    net=K.ProposalKeypointNet(np.load(HERE.parent/'weights'/'kpnet_proposal.npy'))
    pol=A.ApproachPolicy(np.load(HERE.parent/'weights'/'approach_policy_ap2.npy'))
    thr=json.load(open(HERE.parent/'weights'/'servo_abort_threshold.json'))['threshold_mm']
    delta=None
    if sd>0:
        import kin;r=np.random.default_rng(seed+7919);delta=np.asarray(kin.DELTA['B'],float)+np.r_[0,r.normal(0,sd,3),0]
    try:rec=E.run_episode(net,seed,'random',attempts=3,policy=pol,servo_abort_mm=thr,delta=delta,**kw)
    except Exception as e:rec=dict(seed=seed,truth_deg=0.0,truth_ok=False,ok=False,crash=repr(e)[:200],attempts=[])
    rec['trace']=trace;rec['error_sd']=sd;rec['kw']=kw;return rec

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',default='62000-62047');ap.add_argument('--error-sd',type=float,default=0.06)
    ap.add_argument('--kw',default='');ap.add_argument('--tag',required=True);ap.add_argument('--workers',type=int,default=6);ap.add_argument('--episode',default='episode3')
    a=ap.parse_args();kw=json.loads(a.kw) if a.kw else D
    lo,_,hi=a.seeds.partition('-');seeds=list(range(int(lo),int(hi or lo)+1))
    import concurrent.futures,multiprocessing as mp
    fn=HERE.parent/'out'/'fu3'/f'{a.tag}.jsonl'
    if fn.exists():fn.unlink()
    with concurrent.futures.ProcessPoolExecutor(min(a.workers,6),mp_context=mp.get_context('spawn')) as pool:
        fs=[pool.submit(_work,(s,a.error_sd,kw,a.episode)) for s in seeds]
        for f in concurrent.futures.as_completed(fs,timeout=3600):
            r=f.result();open(fn,'a').write(json.dumps(r,default=float)+'\n')
            print(r['seed'],r['truth_deg'],r.get('clean_ok'),[(x.get('approach'),x.get('err')) for x in r['attempts']],r.get('wall_s'),flush=True)
if __name__=='__main__':main()
