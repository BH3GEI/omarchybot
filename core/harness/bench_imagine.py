"""Profile / time worldmodel.imagine on recorded inputs (DORA_WM_DUMP=dir during a suite wm run).
  bench_imagine.py DUMPDIR profile    cProfile of one serial rollout per dump + phase timings (cpu seconds)
  bench_imagine.py DUMPDIR time [--workers N] [--reps R]   imagine() wall (cold = first call incl. pool start, warm = later calls)
"""
import sys,os,glob,pickle,time,cProfile,pstats,io,argparse,json
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__)),os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','sim')]
import numpy as np
def load(d):return [pickle.load(open(f,'rb')) for f in sorted(glob.glob(d+'/*.pkl'))]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('dump');ap.add_argument('mode');ap.add_argument('--workers',type=int,default=2);ap.add_argument('--reps',type=int,default=2);ap.add_argument('--out');ap.add_argument('--stride',type=int,default=1);a=ap.parse_args()
    import worldmodel as W,executor,kin
    D=load(a.dump)[::a.stride]
    if a.mode=='det':   # determinism / equivalence: first rollouts of dump 0 and 1, every variant x particle, 'ok','deg','err' only
        res=[]
        for k,d in enumerate(D[:a.reps]):
            ref=next(x for x in d['segs'] if x['id']==d['plan']['target']);mot=executor.motion_model(d['plan'],ref);xml=W.belief_xml(d['segs'],d['plan']['target'],mot,d['planes'])
            for vi,v in enumerate(d['variants']):
                for di,dl in enumerate(d['deltas']):
                    t=time.process_time();o=W.rollout((xml,dl,d['raw0'],d['plan'],v,ref,None));res.append([k,vi,di,o['ok'],o.get('deg',o.get('dz_cm',o.get('moved_cm'))),(o['err'] or {}).get('what'),round(o['sim_s'],1),round(time.process_time()-t,2)])
                    print(res[-1],flush=True)
        import kin;print('memo',kin.IKM_STATS)
        if a.out:json.dump(res,open(a.out,'w'))
        return
    if a.mode=='phases':   # inclusive wall-timers on the hot entry points (no cProfile overhead); one rollout per dump per variant 0..a.reps
        import mujoco,collections,env as E,motion,skills,kin,geom
        T=collections.defaultdict(float);N=collections.defaultdict(int)
        def wrap(obj,name,label):
            f=getattr(obj,name)
            def g(*x,**k):
                t=time.perf_counter()
                try:return f(*x,**k)
                finally:T[label]+=time.perf_counter()-t;N[label]+=1
            setattr(obj,name,g)
        wrap(mujoco,'mj_step','physics mj_step');wrap(kin.Arm,'ik','IK (kin.Arm.ik)');wrap(kin.Arm,'check','gate (Arm.check)');wrap(E.SimEnv,'__init__','SimEnv init (xml compile)')
        wrap(W.OraclePerceiver,'surface','perception surface (mj_ray)');wrap(W.OraclePerceiver,'locate','perception locate');wrap(E.SimEnv,'tick','tick (ctl+servo+steps)');wrap(E.SimEnv,'send','send (cmd to done)')
        wrap(motion.Motion,'look_solve','look_solve (Nelder-Mead)')
        for k,d in enumerate(D[:2]):
            ref=next(x for x in d['segs'] if x['id']==d['plan']['target']);mot=executor.motion_model(d['plan'],ref);xml=W.belief_xml(d['segs'],d['plan']['target'],mot,d['planes'])
            W.rollout((xml,d['deltas'][0],d['raw0'],d['plan'],d['variants'][1],ref,None))
        T.clear();N.clear();tot=0
        for k,d in enumerate(D[:2]):
            ref=next(x for x in d['segs'] if x['id']==d['plan']['target']);mot=executor.motion_model(d['plan'],ref);xml=W.belief_xml(d['segs'],d['plan']['target'],mot,d['planes'])
            for vi in range(min(a.reps,len(d['variants']))):
                t=time.perf_counter();W.rollout((xml,d['deltas'][0],d['raw0'],d['plan'],d['variants'][vi],ref,None));tot+=time.perf_counter()-t
        print(f'total wall {tot:.2f}s over {sum(min(a.reps,len(d["variants"])) for d in D[:2])} rollouts')
        for l,v in sorted(T.items(),key=lambda x:-x[1]):print(f'  {l:34s} {v:7.2f}s {100*v/tot:5.1f}%  calls {N[l]}')
        return
    if a.mode=='profile':
        for k,d in enumerate(D[:2]):
            ref=next(x for x in d['segs'] if x['id']==d['plan']['target']);v=d['variants'][0]
            mot=executor.motion_model(d['plan'],ref);xml=W.belief_xml(d['segs'],d['plan']['target'],mot,d['planes'])
            args=(xml,d['deltas'][0],d['raw0'],d['plan'],v,ref,None)
            W.rollout(args)  # warm imports
            pr=cProfile.Profile();c0=time.process_time();pr.enable();out=W.rollout(args);pr.disable()
            print(f'--- dump {k}: {len(d["variants"])} variants x {len(d["deltas"])} particles; one rollout cpu {time.process_time()-c0:.2f}s',out)
            s=io.StringIO();pstats.Stats(pr,stream=s).sort_stats('cumulative').print_stats(32);print(s.getvalue()[:6000])
            s=io.StringIO();pstats.Stats(pr,stream=s).sort_stats('tottime').print_stats(14);print(s.getvalue()[:3500])
    else:
        wm=W.WorldModel(particles=3,workers=a.workers);res=[]
        for r in range(a.reps):
            for k,d in enumerate(D):
                wm.deltas=[np.array(x) for x in d['deltas']];t=time.time();o=wm.imagine(d['segs'],d['plan'],d['variants'],d['raw0'],d['planes'])
                res.append(dict(rep=r,dump=k,n=len(d['variants'])*len(d['deltas']),wall=round(time.time()-t,2),p=[x[1] for x in o],v=[json.dumps(x[0],sort_keys=True) for x in o]))
                print(res[-1],flush=True)
        wm.close()
        if a.out:json.dump(res,open(a.out,'w'))
if __name__=='__main__':main()
