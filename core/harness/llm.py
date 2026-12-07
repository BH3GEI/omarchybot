"""Slow-layer model client: Anthropic Messages API (any compatible endpoint).
Configure with DORA_LLM_BASE / DORA_LLM_KEY / DORA_LLM_MODEL. Without them the key is read at run time from the pi agent
config if present (provider "relay": ~/.pi/agent/relay.json; fallback provider "mine" in models.json); never stored here.
Paths that do not call a model (memory, retry, wm) run without any LLM configuration.
Relay down (SSL/connection error, 5xx)? Direct Kimi: export DORA_LLM_PROVIDER=mine DORA_LLM_MODEL=kimi-for-coding-highspeed.
With the default provider the client also falls back to that by itself after the relay fails (key still read from pi's config at run time)."""
import json,os,time,base64,io,urllib.request,urllib.error
from pathlib import Path
def _cfg():
    base,key,model=os.environ.get('DORA_LLM_BASE'),os.environ.get('DORA_LLM_KEY'),os.environ.get('DORA_LLM_MODEL')
    prov=os.environ.get('DORA_LLM_PROVIDER','relay')
    if not (base and key):
        if prov=='relay':p=json.load(open(Path.home()/'.pi/agent/relay.json'));base=base or p['baseUrl'];key=key or p['apiKey']
        else:
            p=json.load(open(Path.home()/'.pi/agent/models.json'))['providers'][prov]
            base=base or p['baseUrl'];key=key or p.get('apiKey') or json.load(open(Path.home()/'.pi/agent/auth.json'))[prov]['key']
    return base.rstrip('/'),key,model or ('kimi/kimi-for-coding-highspeed' if prov=='relay' else 'kimi-for-coding')
try:BASE,KEY,MODEL=_cfg()
except (OSError,KeyError,ValueError,AttributeError):BASE=KEY=None;MODEL=os.environ.get('DORA_LLM_MODEL')   # no LLM configured: only LLM paths fail
_FELL_BACK=False
def _fallback():
    """relay unreachable -> provider 'mine' (direct Kimi); once only, and only when the user did not pick a provider/base"""
    global BASE,KEY,MODEL,_FELL_BACK
    if _FELL_BACK or os.environ.get('DORA_LLM_PROVIDER','relay')!='relay' or os.environ.get('DORA_LLM_BASE'):return False
    try:
        p=json.load(open(Path.home()/'.pi/agent/models.json'))['providers']['mine']
        BASE=p['baseUrl'].rstrip('/');KEY=p.get('apiKey') or json.load(open(Path.home()/'.pi/agent/auth.json'))['mine']['key'];MODEL='kimi-for-coding-highspeed'
    except Exception:return False
    _FELL_BACK=True;print('llm: relay failed, falling back to direct Kimi (provider mine)',flush=True);return True
STATS={'calls':0,'s':0.0,'in':0,'out':0}
# Replay tape (A/B comparisons across MuJoCo versions): DORA_LLM_TAPE=file.json. Answers are keyed by TAPE_SCOPE (set by
# run.py to "<task>-<seed>") and the call ordinal inside that scope; a missing key calls the model and records the answer.
TAPE_SCOPE='';_tape_n={}
# DORA_LLM_TIMEOUT: seconds per request (default 180); a local CPU model (llama-server) needs far more
TIMEOUT=float(os.environ.get('DORA_LLM_TIMEOUT') or 180)
def image_block(rgb):
    """numpy HxWx3 RGB uint8 or JPEG bytes -> content block"""
    if not isinstance(rgb,(bytes,bytearray)):
        from PIL import Image
        b=io.BytesIO();Image.fromarray(rgb).save(b,'JPEG',quality=85);rgb=b.getvalue()
    return {'type':'image','source':{'type':'base64','media_type':'image/jpeg','data':base64.b64encode(rgb).decode()}}
def chat(content,system=None,max_tokens=4000,model=None,retries=3,thinking=None):
    """content: str or list of blocks. Returns the text answer."""
    tape=os.environ.get('DORA_LLM_TAPE')
    if tape:
        n=_tape_n[TAPE_SCOPE]=_tape_n.get(TAPE_SCOPE,0)+1;key=f'{TAPE_SCOPE}#{n}'
        T=json.load(open(tape)) if os.path.exists(tape) else {}
        if key in T:STATS['calls']+=1;return T[key]
        out=_chat(content,system,max_tokens,model,retries,thinking);T[key]=out;json.dump(T,open(tape,'w'),indent=1);return out
    return _chat(content,system,max_tokens,model,retries,thinking)
def _chat(content,system=None,max_tokens=4000,model=None,retries=3,thinking=None):
    msg={'model':model or MODEL,'max_tokens':max_tokens,'messages':[{'role':'user','content':content}]}
    if system:msg['system']=system
    if thinking:msg['thinking']={'type':'enabled','budget_tokens':thinking}
    r=_request(msg,retries,model)
    return ''.join(b.get('text','') for b in r['content'] if b['type']=='text')
def _request(msg,retries=3,model=None):
    """POST one Messages request (with retries / relay fallback), update STATS, return the response dict"""
    if not (BASE and KEY):raise RuntimeError('LLM not configured: set DORA_LLM_BASE, DORA_LLM_KEY and DORA_LLM_MODEL')
    req=lambda:urllib.request.Request(BASE+'/v1/messages',data=json.dumps(msg).encode(),
        headers={'content-type':'application/json','x-api-key':KEY,'authorization':'Bearer '+KEY,'anthropic-version':'2023-06-01','user-agent':'dora-harness/0.1'})
    for k in range(retries):
        t0=time.time()
        try:r=_post(msg) if CURL else json.load(urllib.request.urlopen(req(),timeout=TIMEOUT));break
        except urllib.error.HTTPError as e:
            err=e.read().decode()[:400]
            if k==retries-1 or e.code<500 and e.code!=429:raise RuntimeError(f'LLM HTTP {e.code}: {err}')
            time.sleep(2**k*3)
        except (urllib.error.URLError,TimeoutError,OSError) as e:
            if _fallback():msg['model']=model or MODEL;continue
            if k==retries-1:raise
            time.sleep(2**k*3)
    STATS['calls']+=1;STATS['s']+=time.time()-t0;u=r.get('usage',{})
    STATS['in']+=(u.get('input_tokens') or 0)+(u.get('cache_read_input_tokens') or 0)+(u.get('cache_creation_input_tokens') or 0);STATS['out']+=u.get('output_tokens') or 0
    STATS.setdefault('log',[]).append((round(time.time()-t0,2),u.get('input_tokens') or 0,u.get('cache_read_input_tokens') or 0,u.get('output_tokens') or 0))
    return r
def messages(msgs,system=None,tools=None,max_tokens=2000,model=None,retries=3):
    """multi-turn call with tools (harness/react.py): msgs = Anthropic messages list; returns the response dict
    (content blocks: text / tool_use, stop_reason, usage)"""
    msg={'model':model or MODEL,'max_tokens':max_tokens,'messages':msgs}
    if system:msg['system']=system
    if tools:msg['tools']=tools
    return _request(msg,retries,model)
# DORA_LLM_CURL=1: send through the curl binary instead of urllib (a macOS mini: a Python process started under nohup is
# refused LAN routes -- "No route to host" to the LAN proxy -- by local-network privacy; curl is not). The key goes to
# curl on stdin (config), never on the command line; the body through a temp file.
CURL=os.environ.get('DORA_LLM_CURL','')
def _post(msg):
    import subprocess,tempfile
    with tempfile.NamedTemporaryFile('w',suffix='.json',delete=False) as f:json.dump(msg,f);fn=f.name
    try:
        cfg=f'header = "x-api-key: {KEY}"\nheader = "authorization: Bearer {KEY}"\n'
        px=os.environ.get('https_proxy') or os.environ.get('HTTPS_PROXY')
        cmd=['curl','-sS','-m',str(int(TIMEOUT)),'-A','curl/8','-H','content-type: application/json','-H','anthropic-version: 2023-06-01','-K','-',
             '--data-binary','@'+fn,'-w','\n%{http_code}',BASE+'/v1/messages']+(['-x',px] if px else [])
        p=subprocess.run(cmd,input=cfg,capture_output=True,text=True,timeout=TIMEOUT+20)
    finally:os.unlink(fn)
    if p.returncode:raise urllib.error.URLError(f'curl exit {p.returncode}: {p.stderr[:200]}')
    body,_,code=p.stdout.rpartition('\n');code=int(code or 0)
    if code!=200:raise urllib.error.HTTPError(BASE,code,body[:400],{},io.BytesIO(body.encode()))
    return json.loads(body)
def json_from(text):
    """last complete {...} JSON object in a reply (models wrap JSON in prose/fences); ValueError if none"""
    starts=[i for i,ch in enumerate(text) if ch=='{'];best=None
    for s in starts:
        depth=0;instr=False;esc=False
        for i in range(s,len(text)):
            ch=text[i]
            if instr:
                if esc:esc=False
                elif ch=='\\':esc=True
                elif ch=='"':instr=False
                continue
            if ch=='"':instr=True
            elif ch=='{':depth+=1
            elif ch=='}':
                depth-=1
                if depth==0:
                    try:best=json.loads(text[s:i+1])
                    except ValueError:pass
                    break
        if best is not None and isinstance(best,dict) and len(best)>1:return best
    raise ValueError('no JSON object in reply: '+text[:300])
if __name__=='__main__':
    import numpy as np
    t=time.time();img=np.zeros((120,160,3),np.uint8);img[30:90,40:80]=(230,80,10)
    print(chat([image_block(img),{'type':'text','text':'One short sentence: what colour is the rectangle and roughly where (left/right)?'}],max_tokens=300),round(time.time()-t,1),'s',STATS)
