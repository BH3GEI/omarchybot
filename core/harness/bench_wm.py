"""CPU time + outcomes of imagined rollouts, serial and in-process, on recorded imagine inputs (DORA_WM_DUMP pickles).
Builds the belief worlds exactly as WorldModel.imagine does (one xml per particle, particle_view unless DORA_WM_FRAMES=0),
so it runs unchanged on branches with and without the speed work (twin-wmfit vs twin-integ2) for an A/B.
    bench_wm.py OUT.json DUMP.pkl [DUMP.pkl ...] [--max N]
Rows: [dump, variant, particle, ok, deg, err, sim_s, cpu_s]; DORA_WM_PROBE=1 like calibrate.py."""
import sys,os,pickle,time,json,argparse
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__)),os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','sim')]
os.environ.setdefault('DORA_WM_PROBE','1')
import numpy as np
def main():
    ap=argparse.ArgumentParser();ap.add_argument('out');ap.add_argument('dumps',nargs='+');ap.add_argument('--max',type=int,default=0);a=ap.parse_args()
    import worldmodel as W,executor
    frames=os.environ.get('DORA_WM_FRAMES','1')!='0';rows=[];n=0;c0=time.process_time();w0=time.time()
    for k,f in enumerate(a.dumps):
        d=pickle.load(open(f,'rb'));segs,plan,planes=d['segs'],d['plan'],d['planes'];ref=next(x for x in segs if x['id']==plan['target'])
        t=time.process_time();xmls=[]
        for dl in d['deltas']:
            dl=np.asarray(dl,float);sv=W.particle_view(segs,dl) if frames else segs;rv=next(x for x in sv if x['id']==plan['target'])
            dz=np.mean(np.asarray(rv['P'])[:,2])-np.mean(np.asarray(ref['P'])[:,2])
            xmls.append(W.belief_xml(sv,plan['target'],executor.motion_model(plan,rv),[z+dz for z in planes] if frames else planes))
        print(f'dump {k} {os.path.basename(f)}: xml build cpu {time.process_time()-t:.2f}s',flush=True)
        for vi,v in enumerate(d['variants']):
            for di,dl in enumerate(d['deltas']):
                if a.max and n>=a.max:break
                t=time.process_time();o=W.rollout((xmls[di],list(dl),d['raw0'],plan,v,W._slim(ref),None));n+=1
                rows.append([k,vi,di,o['ok'],o.get('deg'),(o['err'] or {}).get('what'),o['sim_s'],round(time.process_time()-t,2)])
                print(rows[-1],flush=True);json.dump(rows,open(a.out,'w'))
    print(f'total rollouts {n} cpu {time.process_time()-c0:.1f}s wall {time.time()-w0:.1f}s',flush=True)
    try:
        import kin;print('memo',kin.IKM_STATS)
    except Exception:pass
if __name__=='__main__':main()
