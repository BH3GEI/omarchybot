"""Concurrency load test for the relay Inkling (no simulation): replays captured planning requests (DORA_LLM_DUMP files)
with C independent sessions at once, each its own one-shot request. Key from env DORA_LLM_KEY, base DORA_LLM_BASE.
    python3 stress.py OUT.jsonl DUMPDIR --levels 1,4,8,16,32 --rounds 3
Per request: level, file, status, wall s, tokens, parsed plan (target/motion/pivot/direction), match with the reference
plan (the reply recorded in the dump, i.e. the one the episode executed)."""
import sys,os,json,time,glob,argparse,threading,urllib.request,urllib.error
sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..','harness'))
from llm import json_from
ap=argparse.ArgumentParser();ap.add_argument('out');ap.add_argument('dump');ap.add_argument('--levels',default='1,4,8,16,32');ap.add_argument('--rounds',type=int,default=3);ap.add_argument('--gap',type=float,default=0)
a=ap.parse_args();BASE=os.environ['DORA_LLM_BASE'].rstrip('/');KEY=os.environ['DORA_LLM_KEY']
D=[json.load(open(f))|{'f':os.path.basename(f)} for f in sorted(glob.glob(a.dump+'/*.json'))]
def key(p):o=p.get('object',{});return (str(p.get('target')),o.get('motion'),o.get('pivot'),o.get('direction'))
for d in D:
    d['ref']=key(json_from(''.join(b.get('text','') for b in d['reply']['content'] if b['type']=='text')))
print(len(D),'requests; refs',[d['ref'] for d in D],flush=True)
lock=threading.Lock();fo=open(a.out,'a')
def one(level,d,rnd):
    t=time.time();rec=dict(level=level,round=rnd,f=d['f'],ref=d['ref'],t0=round(t,1))
    try:
        rq=urllib.request.Request(BASE+'/v1/messages',data=json.dumps(d['request']).encode(),headers={'content-type':'application/json','x-api-key':KEY,'anthropic-version':'2023-06-01','user-agent':'dora-harness/0.1'})
        r=json.load(urllib.request.urlopen(rq,timeout=300));rec['status']=200
        txt=''.join(b.get('text','') for b in r['content'] if b['type']=='text');u=r.get('usage',{})
        tm=u.get('timings') or {};rec.update(tin=u.get('input_tokens'),tout=u.get('output_tokens'),queue_s=tm.get('queue_s'),ttft_s=tm.get('ttft_s'),inf_s=tm.get('inference_s'))
        try:rec['plan']=key(json_from(txt));rec['match']=rec['plan']==tuple(d['ref'])
        except ValueError:rec['plan']=None;rec['match']=False
    except urllib.error.HTTPError as e:rec['status']=e.code;rec['err']=e.read().decode()[:200]
    except Exception as e:rec['status']=0;rec['err']=repr(e)[:200]
    rec['s']=round(time.time()-t,2)
    with lock:fo.write(json.dumps(rec)+'\n');fo.flush()
for level in map(int,a.levels.split(',')):
    for rnd in range(a.rounds):
        th=[threading.Thread(target=one,args=(level,D[i%len(D)],rnd)) for i in range(level)];t=time.time()
        [x.start() for x in th];[x.join() for x in th]
        print(f'level {level} round {rnd}: {time.time()-t:.1f} s',flush=True);time.sleep(a.gap)
