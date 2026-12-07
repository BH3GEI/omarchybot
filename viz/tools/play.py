"""Viewer server with "在线运行": static site (Range support, as serve.py) + a one-at-a-time queue that runs a recorded twin
episode on this machine, follows it live, then renders and files it as a replay.
  $PY viz/tools/play.py SITE_DIR PORT CODE_DIR          (on the compute host only; $PY = the suite venv, it needs mujoco for liverender)
CODE_DIR is a synced copy of the twin-v2 tree (switch defaults of twin-integ4: DORA_TURN=student, critic ranking on retry). Everything a run writes is under
SITE_DIR/play/: run/<id>/ (worker log, trace while running), ep/<id>/ (the finished replay), index.json, jobs.json.
API
  GET  /api/play                      jobs (newest first) + options
  POST /api/play  {task,seed,path,level,turn,critic}   queue a run (max 1 running, MAXQ waiting)
  GET  /api/play/<id>?from=N          job + decision events N.. (parsed like the replay) + latest frames
  POST /api/play/<id>/cancel          stop a queued or running job (kills only the process group it started)"""
import os,sys,json,re,time,threading,subprocess,signal,shutil,traceback
from pathlib import Path
from http.server import ThreadingHTTPServer
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import serve,build_episode as BE,taskmeta as TMM

SITE=Path(sys.argv[1]).resolve();PORT=int(sys.argv[2]);CODE=Path(sys.argv[3]).resolve()
PLAY=SITE/'play';RUNS=PLAY/'run';STATE=PLAY/'jobs.json';RUNS.mkdir(parents=True,exist_ok=True)
PY=os.environ.get('PY') or sys.executable
FF=os.path.expanduser('~/dora/vizvenv/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-aarch64-v9.0')
CRITIC_MODEL='tools_critic/models/valve_v2_mlp5.json'
GEN_PATHS=['memory','retry']   # the generated tasks have no world-model path
OPTS=dict(tasks=['valve_turn']+TMM.GEN,paths=['memory','wm','retry'],levels=[0.0,0.3,0.6,1.0],turn=['default','off'],critic=['default','off','on'],seeds=[0,1199])
MAXQ=4
lock=threading.Lock();wake=threading.Condition(lock)
jobs=json.loads(STATE.read_text()) if STATE.exists() else []
for j in jobs:
    if j['status'] in('running','queued'):j.update(status='error',stage='服务重启，本局中断',ended=time.time())

def save():
    tmp=STATE.with_suffix('.tmp');tmp.write_text(json.dumps(jobs,ensure_ascii=False,indent=1));os.replace(tmp,STATE)
def public(j):return {k:v for k,v in j.items() if k!='pgids'}

def new_job(c):
    try:
        cfg=dict(task=str(c.get('task','valve_turn')),seed=int(c['seed']),path=str(c['path']),level=float(c.get('level',0.6)),
                 turn=str(c.get('turn','default')),critic=str(c.get('critic','default')))
        if cfg['turn']=='student':cfg['turn']='default'
    except Exception as e:raise ValueError(f'参数不对：{e}')
    if cfg['task'] not in OPTS['tasks']:raise ValueError(f"任务只能是 {OPTS['tasks']}")
    if cfg['task']!='valve_turn' and cfg['path'] not in GEN_PATHS:raise ValueError(f'新任务只有 {GEN_PATHS} 两条路径')
    if not OPTS['seeds'][0]<=cfg['seed']<=OPTS['seeds'][1]:raise ValueError('种子范围 0–1199（≥1000 是留出种子）')
    for k,o in (('path','paths'),('level','levels'),('turn','turn'),('critic','critic')):
        if cfg[k] not in OPTS[o]:raise ValueError(f'{k} 只能是 {OPTS[o]}')
    with lock:
        if sum(j['status']=='queued' for j in jobs)>=MAXQ:raise ValueError(f'排队已满（最多 {MAXQ} 局在等），稍后再试')
        n=max([j['n'] for j in jobs],default=0)+1
        j=dict(id=f"p{n:03d}-{cfg['path']}-{cfg['seed']}",n=n,cfg=cfg,status='queued',stage='排队中',created=time.time(),
               started=None,ended=None,error=None,result=None,pgids=[])
        jobs.append(j);save();wake.notify_all()
    return j

def label(c):
    s=[f"{c['path']} · 种子 {c['seed']} · 难度 L{c['level']:g}"]
    if c['task']!='valve_turn':s.insert(0,c['task'])
    if c['turn']=='off':s.append('转角估计关')
    if c['critic']!='default':s.append('打分器'+('强开' if c['critic']=='on' else '关'))
    return ' · '.join(s)

def spawn(j,cmd,log,env=None):
    p=subprocess.Popen(['nice','-n','5',*cmd],cwd=CODE,stdout=open(log,'ab'),stderr=subprocess.STDOUT,env=env,start_new_session=True)
    with lock:j['pgids'].append(p.pid);save()
    return p

def run(j):
    c=j['cfg'];d=RUNS/j['id'];d.mkdir(parents=True,exist_ok=True);tr=d/'trace';name=f"{c['task']}-{c['path']}-{c['seed']}";td=tr/name
    job=dict(task=c['task'],path=c['path'],seed=c['seed'],split='heldout' if c['seed']>=1000 else 'train',error='random',out=str(d/'row.json'),port=8960)
    if c['level']>0:job['hard']=dict(level=c['level'],axes=None,fix={})
    env={k:v for k,v in os.environ.items() if not k.startswith(('DORA_','SUITE_'))}
    env.update(PYTHONUNBUFFERED='1',DORA_TRACE=str(tr),DORA_TRACE_LIVE='10',DORA_WM_WORKERS='6',
               AISLE_SRC=os.path.expanduser('~/dora/shared/aisle_src'),
               # the memory/wm/retry paths make no LLM calls; llm.py still reads a config at import. Same provider as drun.sh,
               # placeholder key (no key is stored on the mini): an unexpected call would fail loudly as llm_error
               DORA_LLM_BASE='https://api.kimi.com/coding',DORA_LLM_PROVIDER='mine',DORA_LLM_MODEL='kimi-for-coding-highspeed',DORA_LLM_KEY='none-on-play-server',no_proxy='127.0.0.1,localhost',NO_PROXY='127.0.0.1,localhost')
    # twin-v2 defaults (integ4): DORA_TURN=student, critic ranks retry attempts only. 'default' leaves the variable unset.
    if c['turn']=='off':env['DORA_TURN']='off'
    if c['critic']=='off':env['DORA_WM_CRITIC']='off'
    elif c['critic']=='on' and c['task']=='valve_turn':env.update(DORA_WM_CRITIC=CRITIC_MODEL,DORA_WM_CRITIC_K='3')
    if c['task']!='valve_turn':   # the critic model was trained on valve_turn only; integ4's default (on for retry) would rank gen-task attempts with it
        env.update(SUITE_GEN='1',DORA_WM_CRITIC='off')
    j['env']={k:v for k,v in env.items() if k.startswith('DORA_') and k!='DORA_LLM_KEY'};j['job']=job
    log=d/'log.txt'
    with lock:j.update(status='running',stage='仿真中',started=time.time(),trace=f'play/run/{j["id"]}/trace/{name}/');save()
    w=spawn(j,[PY,'-m','evalsuite.worker',json.dumps(job)],log,env)
    lr=spawn(j,[PY,str(HERE/'liverender.py'),str(td),'1.0'],d/'liverender.log',env)
    rc=w.wait()
    try:lr.wait(timeout=10)
    except subprocess.TimeoutExpired:os.killpg(lr.pid,signal.SIGTERM)
    if j['status']=='cancelled':return
    if rc!=0 or not (td/'row.json').exists():raise RuntimeError(f'worker 退出码 {rc}，没有结果（看 play/run/{j["id"]}/log.txt）')
    row=json.loads((td/'row.json').read_text())
    with lock:j.update(stage='渲染视频',result=dict(ok=row['ok'],claim=row.get('claim'),deg=(row.get('info') or {}).get(TMM.meta(c['task'])['key']),failure=row.get('failure'),
                       n_attempts=row.get('n_attempts'),cmds=row.get('cmds'),sim_s=row.get('sim_s'),wall_s=row.get('wall_s'),llm_calls=row.get('llm_calls'),wm_rollouts=row.get('wm_rollouts')));save()
    vid=d/'video.mp4';r=spawn(j,[PY,str(HERE/'render.py'),str(td),str(vid),FF],d/'render.log',env).wait()
    if r!=0:raise RuntimeError('渲染失败（看 render.log）')
    with lock:j['stage']='整理回放';save()
    BE.build(td,vid,j['id'],f"在线运行 #{j['n']}：{label(c)}",
             f"页面上开的一局（{time.strftime('%m-%d %H:%M',time.localtime(j['started']))}，the compute host，mujoco 3.17，DORA_TRACE 录制）。开关："+(', '.join(f'{k}={v}' for k,v in j['env'].items() if k not in('DORA_TRACE','DORA_TRACE_LIVE','DORA_WM_WORKERS') and not k.startswith('DORA_LLM')) or 'twin-v2 默认'),
             dest=PLAY,sub='ep',index='index.json',extra=dict(cfg=c,play=True))
    for f in ('model.mjb','qpos.npz'):(td/f).unlink(missing_ok=True)   # big; the video has it all
    vid.unlink(missing_ok=True)   # copied into ep/<id>/

def runner():
    while True:
        with lock:
            while not any(j['status']=='queued' for j in jobs):wake.wait()
            j=next(j for j in jobs if j['status']=='queued')
            j['status']='running';save()
        try:run(j)
        except Exception as e:
            traceback.print_exc()
            with lock:
                if j['status']!='cancelled':j.update(status='error',error=str(e)[:400])
        with lock:
            if j['status']=='running':j.update(status='done',stage='完成')
            j['ended']=time.time();j['pgids']=[];save()

def cancel(jid):
    with lock:
        j=next((x for x in jobs if x['id']==jid),None)
        if not j or j['status'] not in('queued','running'):return False
        st=j['status'];j.update(status='cancelled',stage='已取消',ended=time.time());save()
        pg=list(j['pgids']) if st=='running' else []
    for p in pg:
        try:os.killpg(p,signal.SIGTERM)
        except ProcessLookupError:pass
    return True

_cache={}
def events(j,frm):
    """decision events of a (running or finished) job, parsed by the same classifier as the replays"""
    if not j.get('trace'):return [],{},None,0
    td=SITE/j['trace'];f=td/'events.jsonl'
    if not f.exists():return [],{},None,0
    st=dict(att=0,grasp=0,belief=None);ev=[];last={}
    for l in f.read_text().splitlines():
        try:e=json.loads(l)
        except Exception:break   # a line still being written
        if e['k']=='log':
            x=BE.classify(e['text'],st);x.update(t=e['t'],w=e['w'],att=st['att']);ev.append(x)
        elif e['k']=='img':last[e['tag']]=dict(t=e['t'],src=j['trace']+e['f'])
        elif e['k']=='truth':ev.append(dict(type='truth',t=e['t'],att=st['att'],title='回合结束：读孪生真值打分',detail=''))
    live=None
    if (td/'live.jpg').exists():
        try:live=dict(src=j['trace']+'live.jpg?v='+str(int((td/'live.jpg').stat().st_mtime*1000)),t=json.loads((td/'live.json').read_text())['t'])
        except Exception:pass
    return ev[frm:],last,live,len(ev)

class H(serve.H):
    def _json(s,code,obj):
        b=json.dumps(obj,ensure_ascii=False,default=float).encode();s.send_response(code)
        s.send_header('Content-Type','application/json; charset=utf-8');s.send_header('Content-Length',str(len(b)));s.end_headers();s.wfile.write(b)
    def do_GET(s):
        p=s.path.split('?')[0]
        if p=='/api/play':
            with lock:L=[public(j) for j in reversed(jobs)][:40]
            return s._json(200,dict(jobs=L,opts=OPTS,maxq=MAXQ,now=time.time()))
        if m:=re.match(r'/api/play/([\w-]+)$',p):
            q=dict(x.split('=',1) for x in s.path.split('?',1)[1].split('&') if '=' in x) if '?' in s.path else {}
            with lock:j=next((public(x) for x in jobs if x['id']==m[1]),None)
            if not j:return s._json(404,dict(error='没有这一局'))
            ev,last,live,n=events(j,int(q.get('from',0) or 0))
            return s._json(200,dict(job=j,events=ev,n=n,imgs=last,live=live,now=time.time()))
        return super().do_GET()
    def do_POST(s):
        p=s.path.split('?')[0];n=int(s.headers.get('Content-Length') or 0)
        if n>4096:return s._json(413,dict(error='太大'))
        body=s.rfile.read(n) if n else b'{}'
        try:
            if p=='/api/play':return s._json(200,dict(job=public(new_job(json.loads(body or b'{}')))))
            if m:=re.match(r'/api/play/([\w-]+)/cancel$',p):return s._json(200 if cancel(m[1]) else 409,dict(ok=True))
        except ValueError as e:return s._json(400,dict(error=str(e)))
        return s._json(404,dict(error='?'))

if __name__=='__main__':
    save();threading.Thread(target=runner,daemon=True).start()
    os.chdir(SITE);ThreadingHTTPServer(('0.0.0.0',PORT),H).serve_forever()
