"""code-as-policy (DORA_CODEPOL=1, suite paths 'codepol' / 'codepol_mem'; nothing else imports this module).

After Apple AMP1 (arXiv 2611.09892, apple-aiml-research/ml-amp): the LLM controls the robot by writing Python in a
persistent kernel against a robot API, instead of returning one JSON plan (the 'llm' path) or one pose per call (the
'react' baseline). The API is our own harness, unchanged: the survey/segmentation (perception.py), the fast-layer
skills (skills.py: grasp, turn, lift, move, push, release, retreat, rest), the IK screening (router.Harness.screen, the
analogue of AMP's preview/check) and the perception-only verification (router.Harness.verify). Additions in the spirit
of AMP: the model can look again from any point (look), correct the scene model (fix / define / forget: object
position, size, long axis), see images when it asks for them (show), and compose primitives into new functions.

Skill memory: an episode that the robot itself verified as done ends with one extra call in which the model packages
what worked as `def skill(robot):` (no hard-coded ids or coordinates). DORA_CODEPOL_SAVE=<lib.json> stores it under the
task text. Path 'codepol_mem' (library DORA_CODEPOL_LIB, default plans/codepol_skills.json, read-only during the
suite) first runs the stored skill with no LLM call (reflex) and hands over to the model only if it fails.

Sandbox (the model's code runs in this process, next to the simulator): AST check (imports limited to math/numpy,
no names or attributes starting with '_', no frame/code-object attributes, no str.format, no bare except, no class
definitions), a whitelist of builtins, a numpy proxy without file I/O, and a wall-clock timeout per cell
(DORA_CODEPOL_TIMEOUT, default 240 s, SIGALRM). This bounds mistakes; it is not a security boundary against a hostile
model (AMP1 runs its kernel in bubblewrap). Suite limits (sim_s, cmds) still apply: LimitHit is a BaseException and
the sandbox never catches it."""
import ast,io,json,math,os,re,signal,time,traceback,copy
import numpy as np
import llm
import perception as pc
import executor
from skills import SkillError,APPROACH,unit,rot
from motion import Stall
from env import Rejected

ON=os.environ.get('DORA_CODEPOL','0') not in ('0','off','')
MAX_CALLS=int(os.environ.get('DORA_CODEPOL_CALLS','16'))
CELL_TIMEOUT=float(os.environ.get('DORA_CODEPOL_TIMEOUT','240'))
IMAGE_HISTORY=int(os.environ.get('DORA_CODEPOL_IMAGES','2'))
MAXTOK=int(os.environ.get('DORA_CODEPOL_MAXTOK','8000'))
OUT_MAX=6000

# ------------------------------------------------------------------------------------------------ sandbox
class CellTimeout(BaseException):pass
class SandboxError(Exception):pass

BAD_ATTR=re.compile(r'^(_|gi_|f_|tb_|co_|cr_|ag_|func_)|^(format|format_map|tofile|dump|dumps|load|loads|save|savez|savetxt|loadtxt|fromfile|genfromtxt|memmap|ctypes|ctypeslib|lib|testing|f2py|distutils|DataSource|mro)$')
OK_IMPORT={'math','numpy'}
def check_code(src):
    """raise SandboxError for constructs outside the allowed subset"""
    try:tree=ast.parse(src)
    except SyntaxError as e:raise SandboxError(f'SyntaxError: {e}')
    for n in ast.walk(tree):
        if isinstance(n,(ast.Import,ast.ImportFrom)):
            mods=[a.name for a in n.names] if isinstance(n,ast.Import) else [n.module or '']
            if any(m.split('.')[0] not in OK_IMPORT for m in mods) or isinstance(n,ast.ImportFrom):raise SandboxError('only "import math" and "import numpy as np" are allowed (both are preloaded)')
        elif isinstance(n,ast.Name) and n.id.startswith('_'):raise SandboxError(f'name {n.id!r} not allowed')
        elif isinstance(n,ast.Attribute) and BAD_ATTR.search(n.attr):raise SandboxError(f'attribute .{n.attr} not allowed')
        elif isinstance(n,ast.ExceptHandler) and n.type is None:raise SandboxError('bare "except:" not allowed (catch Exception)')
        elif isinstance(n,ast.ClassDef):raise SandboxError('class definitions not allowed')
        elif isinstance(n,(ast.Global,ast.Nonlocal)):raise SandboxError('global/nonlocal not allowed')
        elif isinstance(n,ast.Name) and n.id in ('BaseException','KeyboardInterrupt','SystemExit','GeneratorExit'):raise SandboxError(f'{n.id} not allowed')
    return tree

class _NP:
    """numpy without file I/O or ctypes"""
    def __init__(s):object.__setattr__(s,'m',np)
    def __getattr__(s,k):
        if BAD_ATTR.search(k) or k in('fromregex','frombuffer','loadtxt'):raise AttributeError(f'numpy.{k} not available')
        return getattr(np,k)
_SAFE_BUILTINS={k:__builtins__[k] if isinstance(__builtins__,dict) else getattr(__builtins__,k) for k in
    ('abs','all','any','bool','dict','divmod','enumerate','float','int','isinstance','len','list','max','min','pow','range',
     'reversed','round','set','sorted','str','sum','tuple','zip','map','filter','repr','hasattr','callable','iter','next',
     'Exception','ValueError','RuntimeError','KeyError','IndexError','TypeError','ZeroDivisionError','AssertionError','ArithmeticError','StopIteration')}

class Kernel:
    """persistent namespace; run(src) -> (stdout+error text, images)"""
    def __init__(s,robot,extra=None):
        s.robot=robot;s.images=[];NP=_NP()
        def _import(name,globals=None,locals=None,fromlist=(),level=0):
            if name=='math':return math
            if name=='numpy':return NP
            raise ImportError(f'import {name} not allowed')
        b=dict(_SAFE_BUILTINS,__import__=_import,print=s._print,show=s._show)
        s.ns={'__builtins__':b,'robot':robot,'np':NP,'math':math}
        if extra:s.ns.update(extra)
    def _print(s,*a,sep=' ',end='\n',**k):
        s.buf.write(sep.join(str(x) for x in a)+end)
        if s.buf.tell()>200000:raise SandboxError('too much output')
    def _show(s,img,caption=''):
        if len(s.images)>=3:s._print('(show: at most 3 images per cell; skipped)');return
        if isinstance(img,str):img=s.robot._named_image(img)
        s.images.append((np.asarray(img),str(caption)))
    def run(s,src,timeout=CELL_TIMEOUT):
        s.buf=io.StringIO();s.images=[];err=None
        try:tree=check_code(src)
        except SandboxError as e:return f'REFUSED by the sandbox: {e}',[],'refused'
        # value of a trailing expression is printed, as in a notebook
        last=None
        if tree.body and isinstance(tree.body[-1],ast.Expr):last=ast.Expression(tree.body.pop().value)
        def alarm(*_):raise CellTimeout()
        old=signal.signal(signal.SIGALRM,alarm);signal.setitimer(signal.ITIMER_REAL,timeout)
        try:
            exec(compile(tree,'<cell>','exec'),s.ns)
            if last is not None:
                v=eval(compile(last,'<cell>','eval'),s.ns)
                if v is not None:s._print(repr(v)[:3000])
        except CellTimeout:err='timeout';s.buf.write(f'\nTIMEOUT: the cell ran longer than {timeout:.0f} s and was interrupted (the robot stopped where it was).\n')
        except Exception as e:
            err='error';tb=traceback.extract_tb(e.__traceback__);tb=[f for f in tb if f.filename=='<cell>']
            loc=f' (line {tb[-1].lineno})' if tb else ''
            info=getattr(e,'info',None)
            s.buf.write(f'\n{type(e).__name__}{loc}: {e}'+(f' {json.dumps(info,default=str)[:400]}' if info else '')+'\n')
        finally:signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old)
        out=s.buf.getvalue()
        if len(out)>OUT_MAX:out=out[:OUT_MAX//2]+f'\n...[{len(out)-OUT_MAX} chars cut]...\n'+out[-OUT_MAX//2:]
        return out,s.images,err

# ------------------------------------------------------------------------------------------------ robot API
def _pub(g):
    """what the model sees of a segment (no point clouds)"""
    return {'id':g['id'],'kind':g['kind'],'parent':g.get('parent'),'color':g['color'],'center_cm':[round(x*100,1) for x in g['ctr']],
            'size_cm':[float(x) for x in g['ext_cm']],'long_axis':[round(float(x),3) for x in g['axis']],'top_cm':float(g['top_cm']),'n_points':int(len(g['P'])),
            **({'source':g['source']} if g.get('source') else {})}

class Robot:
    """The API object the model's code calls (`robot`). Units: the PUBLIC API takes and returns centimetres for positions
    (arm base frame: x forward, y left, z up; the floor is at z = -23 cm) and degrees for angles."""
    def __init__(s,h,log=print):
        s._h=h;s._sk=h.sk;s._env=h.env;s._log=log;s._segs=[];s._views=[];s._ref0={};s._mot=None;s._tgt=None;s._steps=[];s._base=0.0
        s._nid=0;s._wrist=None;s._calls=[];s._last_verify=None
        s._first=None   # (segment, motion) of the first object grasped/pushed in the episode: verify's default reference (cumulative, as the router's ref0)
        s._turn_total=0.0
    # ---- internal
    def _seg(s,i):
        i=str(i);g=next((x for x in s._segs if x['id']==i),None)
        if g is None:raise KeyError(f'no segment {i!r}; ids: {[x["id"] for x in s._segs]}')
        return g
    def _add(s,g,source=None):
        s._nid+=1;g=dict(g,id=str(s._nid));g['P']=np.asarray(g['P'],float)
        if source:g['source']=source
        s._segs.append(g);return g
    def _named_image(s,name):
        if name=='wrist':return s._env.frame().rgb
        if name=='head':return s._env.view()
        m=re.match(r'survey(\d)',name)
        if m:return s._views[int(m.group(1))-1][0]
        raise ValueError(f'unknown image {name!r}: wrist, head, survey1..{len(s._views)}')
    def _cmd(s,name,**k):s._calls.append(name);s._sk.mo.lease(90)
    def _wrap(s,fn):
        try:return fn()
        except Rejected as e:raise SkillError('rejected',detail=str(e)[:200])
        except Stall as e:raise SkillError('blocked',detail=str(e)[:200])
    # ---- perception / scene model
    def survey(s):
        """move the camera through the 4 survey views and rebuild the scene model (ids are renumbered). Returns the table."""
        s._cmd('survey');views,segs,planes=s._h.survey();s._views=views;s._segs=[];s._nid=0;s._planes=planes
        for g in segs:s._add(g)
        s._tgt=None;s._mot=None;s._steps=[];return s.table()
    def segments(s):
        """list of dicts: id, kind ('object' or 'part' of a parent object), parent, color, center_cm, size_cm (extent along
        its principal axes, largest first), long_axis (unit vector), top_cm (above the floor), n_points"""
        return [_pub(g) for g in s._segs]
    def table(s):return pc.describe(s._segs)
    def find(s,color=None,kind=None,near_cm=None,min_size_cm=None):
        """segments matching color (substring, e.g. 'orange') and kind, nearest to near_cm first"""
        out=[g for g in s._segs if (color is None or color in g['color']) and (kind is None or g['kind']==kind) and (min_size_cm is None or max(g['ext_cm'])>=min_size_cm)]
        if near_cm is not None:out.sort(key=lambda g:np.linalg.norm(np.asarray(g['ctr'])*100-np.asarray(near_cm,float)))
        return [_pub(g) for g in out]
    def look(s,at,dist_cm=26):
        """point the wrist camera at a segment id or an [x,y,z] cm point from dist_cm away, segment that one frame and add
        what it sees to the scene model as NEW ids (source 'look'); returns their summaries. show('wrist') to see it."""
        s._cmd('look');p=np.asarray(s._seg(at)['ctr'],float) if isinstance(at,(str,int)) else np.asarray(at,float)/100
        s._wrap(lambda:s._sk.mo.look(p,dist_cm/100))
        f=s._env.frame();segs,_=pc.segment(f,s._sk.m);s._wrist=f
        new=[s._add(g,'look') for g in segs]
        return [_pub(g) for g in new]
    def fix(s,id,shift_cm=None,size_cm=None,long_axis=None):
        """correct the scene model of one segment (AMP define_object): translate it, rescale its extents along its own
        principal axes to size_cm, and/or rotate it about its centre so its long axis becomes long_axis. Returns it."""
        g=s._seg(id);P=np.asarray(g['P'],float);c=np.asarray(g['ctr'],float)
        if long_axis is not None:
            a0=unit(g['axis']);a1=unit(np.asarray(long_axis,float))
            if a0@a1<0:a1=-a1
            v=np.cross(a0,a1);sn=np.linalg.norm(v)
            if sn>1e-6:R=rot(v,math.atan2(sn,a0@a1));P=(P-c)@R.T+c;g['axis']=a1.round(3).tolist()
        if size_cm is not None:
            U=np.linalg.svd(P-c,full_matrices=False)[2];pr=(P-c)@U.T
            ext=np.percentile(pr,97,0)-np.percentile(pr,3,0);want=np.asarray(size_cm,float)/100
            sc=np.where(ext>1e-4,want/np.maximum(ext,1e-4),1.0);P=(pr*sc)@U+c;g['ext_cm']=(want*100).round(1).tolist()
        if shift_cm is not None:
            d=np.asarray(shift_cm,float)/100;P=P+d;c=c+d;g['top_cm']=round(g['top_cm']+d[2]*100,1)
        g['P']=P;g['ctr']=c.round(4).tolist();g['source']='fixed';return _pub(g)
    def define(s,from_ids,label='merged'):
        """one new segment from the points of several (e.g. a part split in two by perception)"""
        gs=[s._seg(i) for i in from_ids];P=np.concatenate([np.asarray(g['P']) for g in gs]);c=P.mean(0)
        U=np.linalg.svd(P-c,full_matrices=False)[2];pr=(P-c)@U.T;ext=np.percentile(pr,97,0)-np.percentile(pr,3,0)
        g=dict(gs[0],P=P,ctr=c.round(4).tolist(),axis=U[0].round(3).tolist(),ext_cm=(ext*100).round(1).tolist(),
               top_cm=round(float(max(x['top_cm'] for x in gs)),1),color=gs[0]['color'],kind=gs[0]['kind'],parent=gs[0].get('parent'))
        return _pub(s._add(g,label))
    def forget(s,id):s._segs=[g for g in s._segs if g['id']!=str(id)];return True
    def ends_cm(s,id):
        """the two ends of a segment along its long axis: (far end, near end) from the robot, cm"""
        a,b=executor.ends(s._seg(id));far,near=(a,b) if np.hypot(*a[:2])>np.hypot(*b[:2]) else (b,a)
        return [round(float(x)*100,1) for x in far],[round(float(x)*100,1) for x in near]
    # ---- object motion model
    def hinge(s,id,pivot='far_end',direction='up'):
        """declare that segment `id` turns about a hinge. pivot: 'far_end' | 'near_end' | another segment id | [x,y,z] cm.
        direction: where the grasped point should move: up/down/left/right/away/toward. Returns the model (pivot cm, axis)."""
        pv=[float(x)/100 for x in pivot] if isinstance(pivot,(list,tuple,np.ndarray)) else pivot
        s._mot=executor.motion_model({'object':{'motion':'hinge','pivot':pv,'direction':direction}},s._seg(id),s._segs)
        s._mot_id=str(id)
        return {'pivot_cm':[round(float(x)*100,1) for x in s._mot['pivot']],'axis':[round(float(x),3) for x in s._mot['axis']]}
    # ---- checks without motion (AMP preview / check)
    def preview(s,id,steps,approach='auto',pivot='far_end',direction='up'):
        """IK screening of a step program on segment id (no motion): for each base offset x approach, the fraction of its
        waypoints the arm can reach. steps as in run_plan, e.g. [{'op':'grasp'},{'op':'turn','deg':90}]. Returns the
        best variants first: [{'approach','base_dx_cm','reach'}]"""
        hinge=any(st.get('op')=='turn' for st in steps)
        plan={'target':str(id),'object':{'motion':'hinge','pivot':pivot,'direction':direction} if hinge else {'motion':'free'},
              'steps':[dict(st,approach=approach) if st.get('op')=='grasp' else st for st in steps]}
        vs=s._h.screen(plan,s._seg(id),segs=s._segs)
        return [{'approach':v['approach'],'base_dx_cm':round(v['base_dx']*100,1),'reach':round(s._h.screen_info.get(executor_vkey(v),{}).get('ik_frac',float('nan')),2)} for v in vs]
    def reachable(s,point_cm,approach='steep'):
        """can the grasp point reach [x,y,z] cm at this approach (named or a tool pitch in rad)? (IK only)"""
        p=np.asarray(point_cm,float)/100;pitch=APPROACH[approach] if isinstance(approach,str) else float(approach)
        try:s._sk.mo.solve(p,pitch);return True
        except ValueError:return False
    # ---- motion (each is one fast-layer skill: closed loop, through the controller gate)
    def base(s,dx_cm):
        """drive the base dx_cm forward (+) / back (-) (|dx| <= 15). The scene model is shifted to stay in the arm frame."""
        s._cmd('base');dx=float(dx_cm)/100
        if abs(dx)>0.15+1e-9:raise ValueError('base move limited to 15 cm per call')
        if abs(dx)<1e-3:return
        s._wrap(lambda:(s._sk.mo.base(0.04*np.sign(dx),0,0,abs(dx)/0.04),s._env.wait(0.3)));s._base+=dx
        for g in s._segs:g['P']=np.asarray(g['P'])-[dx,0,0];g['ctr']=(np.asarray(g['ctr'])-[dx,0,0]).tolist()
        for k,(g,m) in list(s._ref0.items()):
            g=executor.shift(g,[-dx,0,0]);m=dict(m,pivot=(np.asarray(m['pivot'])-[dx,0,0]).tolist()) if m.get('kind')=='hinge' else m;s._ref0[k]=(g,m)
        if s._mot and s._mot.get('kind')=='hinge':s._mot=dict(s._mot,pivot=(np.asarray(s._mot['pivot'])-[dx,0,0]).tolist())
        s._shift_first(dx)
    def _shift_first(s,dx):
        if s._first is None:return
        g,m=s._first;g=executor.shift(g,[-dx,0,0]);m=dict(m,pivot=(np.asarray(m['pivot'])-[dx,0,0]).tolist()) if m.get('kind')=='hinge' else m;s._first=(g,m)
    def grasp(s,id,approach='side',offset=0.0):
        """re-measure segment id from a few cm away (eye in hand) and close the jaws on it. approach: top | steep |
        oblique | side, or a tool pitch in rad. offset: fraction of the half length along the long axis (-1..1)."""
        s._cmd('grasp');g=s._seg(id);s._tgt=str(id)
        if s._mot is None or getattr(s,'_mot_id',None)!=str(id):s._mot={'kind':'free'};s._mot_id=str(id)
        s._ref0.setdefault(str(id),(copy.deepcopy(g),copy.deepcopy(s._mot)));s._steps=[]
        if s._mot.get('kind')=='hinge':s._ref0[str(id)]=(s._ref0[str(id)][0],copy.deepcopy(s._mot))
        if s._first is None:s._first=(copy.deepcopy(g),copy.deepcopy(s._mot))
        from skills import GRIP
        if s._mot['kind']=='hinge' and 'push' in GRIP:s._sk.hinge=(np.asarray(s._mot['pivot'],float),np.asarray(s._mot['axis'],float))
        W=getattr(s._sk,'watcher',None)
        if W is not None:s._wrap(lambda:W.begin(None,g,s._segs,steps=[{'op':'move'}]))   # DORA_WATCHER: pre-carry look, for the move/release checks
        s._wrap(lambda:s._sk.grasp(g,approach,float(offset)))
        return s.state()
    def turn(s,deg):
        """turn the held part about its declared hinge (robot.hinge) by deg (ratchet with re-grasps). Returns degrees counted."""
        s._cmd('turn')
        if not s._mot or s._mot.get('kind')!='hinge':raise SkillError('bad_plan',detail='declare robot.hinge(id, pivot, direction) before turn')
        piv=np.asarray(s._mot['pivot'])+s._sk.state.get('reg',0)
        s._turn_total+=float(deg);s._wrap(lambda:s._sk.turn(piv,s._mot['axis'],float(deg)));s._steps.append({'op':'turn','deg':float(deg)})
        return float(s._sk.state.get('turned',deg))
    def lift(s,dz_cm=6):
        s._cmd('lift');s._wrap(lambda:s._sk.lift(float(dz_cm)/100));s._steps.append({'op':'lift','dz':float(dz_cm)/100})
        W=getattr(s._sk,'watcher',None)
        if W is not None and W.ctx:W.after('lift',{'dz':float(dz_cm)/100})
        return s.holding()
    def move(s,dx_cm=0,dy_cm=0,dz_cm=0):
        """move the held object in a straight line (cm)"""
        s._cmd('move');d=[float(dx_cm)/100,float(dy_cm)/100,float(dz_cm)/100]
        if 'grasp' not in s._sk.state:raise SkillError('bad_plan',detail='move needs a grasp first (robot.grasp)')
        s._wrap(lambda:s._sk.move(d))
        W=getattr(s._sk,'watcher',None)
        if W is not None and W.ctx:s._wrap(lambda:W.after('move',{'dx':d[0],'dy':d[1],'dz':d[2]}))
        s._steps.append({'op':'move','dx':d[0],'dy':d[1],'dz':d[2]})
    def push(s,id,direction,dist_cm):
        """closed jaws behind segment id (opposite the push direction [x,y]), mid-height, slide dist_cm along direction"""
        s._cmd('push');g=s._seg(id);s._tgt=str(id);s._ref0.setdefault(str(id),(copy.deepcopy(g),{'kind':'free'}));s._steps=[]
        if s._first is None:s._first=(copy.deepcopy(g),{'kind':'free'})
        W=getattr(s._sk,'watcher',None)
        try:s._wrap(lambda:s._sk.push(g,[float(direction[0]),float(direction[1]),0],float(dist_cm)/100))
        except SkillError as e:   # DORA_WATCHER: a push stopped by the tracking guard may still have moved the part
            if W is None or e.info.get('what')!='blocked':raise
            s._sk.rest()
        if W is not None:W.begin(None,g,s._segs);s._wrap(lambda:W.after('push',{'dir':list(direction[:2]),'dist':float(dist_cm)/100}))
        s._steps.append({'op':'push','dir':list(direction[:2]),'dist':float(dist_cm)/100})
    def release(s):
        s._cmd('release');s._wrap(s._sk.release)
        W=getattr(s._sk,'watcher',None)
        if W is not None and W.ctx:s._wrap(lambda:W.after('release',{}))
    def retreat(s,d_cm=6):s._cmd('retreat');s._wrap(lambda:s._sk.retreat(float(d_cm)/100))
    def rest(s):s._cmd('rest');s._sk.rest()
    def run_plan(s,plan,approach='side',base_dx_cm=0.0,offset=0.0):
        """run one JSON step program (the 'llm' path's format: {'target','object','steps','success'}) with the fast layer"""
        s._cmd('run_plan');ref=s._seg(plan['target']);s._tgt=str(plan['target']);mot=executor.motion_model(plan,ref,s._segs)
        s._mot=mot;s._mot_id=s._tgt;s._ref0.setdefault(s._tgt,(copy.deepcopy(ref),copy.deepcopy(mot)));s._steps=[st for st in plan['steps'] if st['op'] in('turn','move','lift','push')]
        if s._first is None:s._first=(copy.deepcopy(ref),copy.deepcopy(mot))
        s._turn_total+=sum(float(st.get('deg',90)) for st in plan['steps'] if st['op']=='turn')
        executor.run(s._sk,plan,{'approach':approach,'base_dx':float(base_dx_cm)/100,'offset':float(offset)},ref,segs=s._segs)
        dx=float(base_dx_cm)/100
        if abs(dx)>1e-3:   # executor moved the base and left it there: keep the scene model in the arm frame
            s._base+=dx
            for g in s._segs:g['P']=np.asarray(g['P'])-[dx,0,0];g['ctr']=(np.asarray(g['ctr'])-[dx,0,0]).tolist()
            for k,(g,m) in list(s._ref0.items()):
                g=executor.shift(g,[-dx,0,0]);m=dict(m,pivot=(np.asarray(m['pivot'])-[dx,0,0]).tolist()) if m.get('kind')=='hinge' else m;s._ref0[k]=(g,m)
            s._shift_first(dx)
    # ---- robot state and verification
    def holding(s):return bool(s._sk.mo.holding())
    def state(s):
        st=s._sk.state;out={'holding':s.holding(),'base_moved_cm':round(s._base*100,1)}
        if 'grasp' in st:out['grasp_point_cm']=[round(float(x)*100,1) for x in st['grasp']]
        if 'turned' in st:out['turned_deg']=round(float(st['turned']),1)
        return out
    def verify(s,kind,id=None,deg=None,min_cm=None,tol_cm=None):
        """the robot's own check by perception (releases and backs off first if needed). Reference: the object as FIRST
        grasped/pushed in this episode (cumulative over attempts and re-surveys), or, with id, that segment as first
        grasped/pushed. kind: 'rotated' (the part turned >= the estimator's share of deg about the LATEST declared hinge;
        deg default = all turns commanded this episode; pass the task's total angle), 'moved' (centroid moved >= min_cm),
        'placed' (the object is where the moves since the grasp carried it, within tol_cm), 'lifted' (still held).
        Returns (ok, evidence)."""
        s._cmd('verify')
        if id is None:
            if s._first is None:raise ValueError('verify: nothing grasped or pushed yet')
            ref,mot=s._first
        else:
            if str(id) not in s._ref0:raise ValueError(f'verify: segment {id} was not grasped or pushed')
            ref,mot=s._ref0[str(id)]
        if kind=='rotated' and s._mot and s._mot.get('kind')=='hinge':mot=s._mot   # the latest hinge belief
        steps=list(s._steps)
        if kind=='rotated':steps=[{'op':'turn','deg':float(deg) if deg is not None else (s._turn_total or 90.0)}]
        succ={'kind':kind}
        if min_cm is not None:succ['min_cm']=float(min_cm)
        if tol_cm is not None:succ['tol_cm']=float(tol_cm)
        if kind!='lifted':s._sk.release();s._sk.retreat()
        try:ok,ev=s._h.verify({'success':succ,'steps':steps},ref,mot,None)
        except (Stall,Rejected) as e:ok,ev=False,f'verify failed: {e!r}'[:160]
        s._last_verify=(bool(ok),ev);return bool(ok),ev
def executor_vkey(v):
    from router import vkey;return vkey(v)

API_DOC="""Robot API (object `robot`; positions in CENTIMETRES in the arm base frame: x forward, y left, z up; the floor is
at z = -23 cm; angles in degrees unless said otherwise). Every motion is one closed-loop skill of the robot's fast layer
(it re-measures the target with the wrist camera before contact); a failed skill raises SkillError with .info['what']
in {unreachable, empty_grasp, dropped, blocked, target_lost, cannot_look, rejected, bad_plan}.{watch}

Scene model (from the survey you were given; ids are strings):
  robot.segments() -> [{'id','kind','parent','color','center_cm','size_cm','long_axis','top_cm','n_points'}]
  robot.table() -> text table;  robot.find(color=None, kind=None, near_cm=None, min_size_cm=None) -> segments
  robot.ends_cm(id) -> (far_end, near_end) along the long axis
  robot.survey() -> re-run the 4-view survey, REBUILDS the model (ids renumbered)
  robot.look(id_or_xyz_cm, dist_cm=26) -> look from a new pose; what it sees is ADDED with new ids
  robot.fix(id, shift_cm=None, size_cm=None, long_axis=None) -> correct a segment's position / size / long axis
  robot.define(from_ids, label) -> merge segments into a new one;  robot.forget(id)
Object motion:
  robot.hinge(id, pivot='far_end'|'near_end'|id|[x,y,z], direction='up'|'down'|'left'|'right'|'away'|'toward')
     declares that the part turns about a hinge; `direction` is where the grasped point should move
Checks (no motion):
  robot.preview(id, steps, approach='auto', pivot=..., direction=...) -> [{'approach','base_dx_cm','reach'}] best first
     (IK screening of a step program over base offsets x approaches; reach = fraction of waypoints reachable)
  robot.reachable(point_cm, approach='steep') -> bool
Motion:
  robot.base(dx_cm)                      drive forward/back (|dx| <= 15); the scene model follows
  robot.grasp(id, approach='side', offset=0.0)   approach: 'top' | 'steep' | 'oblique' | 'side' (or a pitch in rad)
  robot.turn(deg)                        turn the held part about the declared hinge (re-grasps by itself)
  robot.lift(dz_cm=6); robot.move(dx_cm, dy_cm, dz_cm)   while holding
  robot.push(id, [dx, dy], dist_cm)      closed jaws behind the object, slide along [dx, dy]
  robot.release(); robot.retreat(d_cm=6); robot.rest()
  robot.run_plan(plan, approach='side', base_dx_cm=0, offset=0)   one JSON step program:
     {'target': id, 'object': {'motion': 'free'|'hinge', 'pivot': ..., 'direction': ...},
      'steps': [{'op':'grasp'}, {'op':'turn','deg':90} | {'op':'lift','dz':0.06} | {'op':'move','dx':0,'dy':0.05,'dz':0}
                | {'op':'push','dir':[0,1],'dist':0.05} | {'op':'release'} | {'op':'retreat'}]}   (metres here)
State and verification:
  robot.holding() -> bool;  robot.state() -> {'holding','grasp_point_cm','turned_deg','base_moved_cm'}
  robot.verify(kind, id=None, deg=None, min_cm=None, tol_cm=None) -> (ok, evidence)   the robot's own check by
     perception against the object as FIRST grasped/pushed in this episode (so it is cumulative over re-tries and
     re-surveys); kind 'rotated' (pass deg = the task's total angle; uses the latest robot.hinge) | 'moved' | 'placed'
     | 'lifted'. It releases and backs off first (except 'lifted').
Images: show('wrist') (current wrist RGB), show('head') (third-person view), show('survey1'..'survey4') (the survey
  views with numbered outlines); at most 3 per cell."""
API_DOC=API_DOC.replace('{watch}',"\n(watcher: with DORA_WATCHER on, push/move/release are checked after they run and redone up to twice; if the step\nstill fails it raises SkillError 'watcher' and .info['detail'] says what was measured)." if os.environ.get('DORA_WATCHER','').strip().lower() not in ('','0','off') else '')

SYSTEM="""You control a small mobile robot arm (SO-101: 5 joints, a single-sided parallel gripper with one moving jaw and
a wrist RGB-D camera, on an omni-wheel base) in a simulated room by writing Python. You get one episode.

Tools:
- python(code): runs code in a persistent kernel (variables and functions survive between calls). Preloaded: `robot`
  (the API below), `np` (numpy), `math`, and `show(name, caption)`. Imports other than math/numpy, file access,
  names starting with '_' and bare `except:` are refused. Each call is interrupted after {timeout:.0f} s. You get
  back what you print (and the value of a last bare expression), the error if one was raised, and the images you show.
- finish(success, note): ends the episode. success = your own judgement that the task is complete; base it on
  robot.verify(...) or on images, not on hope.

Write short, checked code: look at the numbers before you act, write functions when you repeat something, and on a
SkillError read .info and change what the evidence says (approach, base offset, pivot, direction, target), not
everything at once. The robot's arm model is 2-4 cm off; the skills re-measure the target before contact, so
positions from the table are good enough to aim with. You have at most {calls} model calls in total.

{api}"""

DEBRIEF="""The robot verified the task as done. Write ONE reusable Python function that redoes this task from a fresh
start, for the skill library:

def skill(robot):
    \"\"\"<one line: what it does and when it applies>\"\"\"
    ...
    return robot.verify(...)   # (ok, evidence)

Use only the robot API. Do NOT hard-code segment ids or coordinates: find the target from robot.segments() /
robot.find() by colour, kind and size, as you did. Keep what worked (approach, pivot, direction, angles, order of
steps) and the fallbacks that were needed. Reply with the code only, in one ```python block."""

TOOLS=[
 {'name':'python','description':'Run Python in the persistent kernel (robot API preloaded). Returns printed output, errors and shown images.',
  'input_schema':{'type':'object','properties':{'code':{'type':'string'}},'required':['code']}},
 {'name':'finish','description':'End the episode.',
  'input_schema':{'type':'object','properties':{'success':{'type':'boolean'},'note':{'type':'string'}},'required':['success']}},
]

def _key(task):return ' '.join(task.lower().split())
def load_lib(path):
    try:return json.load(open(path))
    except (OSError,ValueError):return {}

class CodePol:
    def __init__(s,env,log=print,lib=None,use_lib=False,task_id=None):
        from router import Harness
        s.env=env;s.log=log;s.h=Harness(env,None,None,log=log,llm_budget=0,use_wm=False,stats=None,task_id=None)
        s.lib_path=lib;s.use_lib=use_lib;s.task_id=task_id
    def episode(s,task,attempts=None):
        import rtime
        rtime.MARKS.clear();rtime.ON[0]=True;rt0=s._rt0=rtime.snap();s._hidden=0.0
        T0=time.time();sim0=s.env.clock()
        rec={'task':task,'path':['codepol'],'attempts':[],'llm_calls':0,'llm_s':0.0,'wm_rollouts':0,'wm_s':0.0,'claim':None,'end':None,'cells':[]}
        s.rec=rec
        robot=Robot(s.h,log=s.log);s.robot=robot
        if getattr(s.h.sk,'watcher',None) is not None:s.h.sk.watcher.task=task
        table=robot.survey();rtime.mark('survey',s.env)
        lib=load_lib(s.lib_path) if s.lib_path else {}
        extra={}
        for k,e in lib.items():   # every stored skill is callable in the kernel as skill_<n>
            if k==_key(task) and not s.use_lib:continue   # zero-shot: the task's own skill stays hidden
            extra[e['name']]=e
        K=Kernel(robot)
        listing=[]
        for name,e in extra.items():
            out,_,err=K.run(e['code']+f'\n{name}=skill\n',timeout=10)
            if err is None:listing.append(f"- {name}(robot): {e.get('doc','')} (stored for: {e.get('task')})")
        reflex=None
        if s.use_lib and _key(task) in lib:
            e=lib[_key(task)];rec['path'].append('skill');s.log(f"  stored skill {e['name']}: running it (no LLM call)")
            t=time.time();out,_,err=K.run(f"result_={e['name']}(robot)\nprint('RESULT', result_)",timeout=max(CELL_TIMEOUT,600))
            s.log('  skill output:',out[-600:].replace('\n',' | '))
            rec['cells'].append({'src':'stored skill','err':err,'s':round(time.time()-t,1),'out':out[-400:]})
            v=robot._last_verify
            if err is None and v and v[0]:
                rec['claim']=True;rec['end']='skill';rec['attempts']=[{'ok':True,'err':None,'evidence':f'stored skill: {v[1]}'}]
                return s._close(rec,T0,sim0,rt0)
            reflex=f"The stored skill {e['name']} for this task was run first and did not succeed. Its output:\n{out[-1500:]}\nThe robot may have moved; robot.survey() rebuilds the scene model."
        system=SYSTEM.format(timeout=CELL_TIMEOUT,calls=MAX_CALLS,api=API_DOC)
        intro=f"Task: {task}\n\nScene model (survey of 4 wrist views; ids are segment ids):\n{table}\n\nRobot state: {json.dumps(robot.state())}"
        if listing:intro+='\n\nReusable skills already in the kernel (from earlier tasks):\n'+'\n'.join(listing)
        if reflex:intro+='\n\n'+reflex
        blocks=[{'type':'text','text':intro+'\n\nSurvey views:'}]
        for k,(img,cap) in enumerate(robot._views):blocks+=[{'type':'text','text':f'survey{k+1}: {cap}'},llm.image_block(img)]
        msgs=[{'role':'user','content':blocks}];nudges=0;good=[]
        while True:
            if rec['llm_calls']>=MAX_CALLS:rec['end']='call_limit';break
            _elide(msgs)
            t=time.time()
            try:r=llm.messages(msgs,system=system,tools=TOOLS,max_tokens=MAXTOK)
            except Exception as e:
                rec['llm_calls']+=1;rec['end']='llm_error';rec['llm_error']=repr(e)[:200];s.log('  llm error',repr(e)[:200]);break
            dt=time.time()-t;rec['llm_calls']+=1;rec['llm_s']+=dt
            content=[b for b in r.get('content',[]) if b.get('type') in('text','tool_use')]
            msgs.append({'role':'assistant','content':content or [{'type':'text','text':'(no answer)'}]})
            calls=[b for b in content if b['type']=='tool_use'];text=' '.join(b.get('text','') for b in content if b['type']=='text').strip()
            if not calls:
                s.log(f"  [{rec['llm_calls']}] {dt:.1f}s no tool call (stop {r.get('stop_reason')}): {text[:300]!r}")
                if nudges>=2:rec['end']='no_tool_call';break
                nudges+=1;msgs.append({'role':'user','content':[{'type':'text','text':'Make exactly one tool call (python or finish).'}]});continue
            c=calls[0];nudges=0;res=[{'type':'tool_result','tool_use_id':x['id'],'content':'Not executed: one tool call per turn.'} for x in calls[1:]]
            inp=c.get('input') or {}
            if c['name']=='finish':
                rec['claim']=bool(inp.get('success',False));rec['end']='finish';rec['note']=str(inp.get('note',''))[:300]
                s.log(f"  [{rec['llm_calls']}] {dt:.1f}s finish {rec['claim']} | {rec['note'][:200]}");break
            if c['name']!='python':
                msgs.append({'role':'user','content':[{'type':'tool_result','tool_use_id':c['id'],'content':f"unknown tool {c['name']}",'is_error':True}]+res});continue
            code=str(inp.get('code',''));s.log(f"  [{rec['llm_calls']}] {dt:.1f}s python ({len(code)} chars) | {text[:160]}")
            for ln in code.splitlines()[:40]:s.log('    >',ln[:160])
            sim1=s.env.clock();t=time.time();out,imgs,err=K.run(code)
            cell={'i':rec['llm_calls'],'llm_s':round(dt,2),'chars':len(code),'err':err,'exec_s':round(time.time()-t,1),'sim_s':round(s.env.clock()-sim1,1),'calls':list(robot._calls)}
            robot._calls=[];rec['cells'].append(cell)
            if err is None:good.append(code)
            s.log('    =>',out[-500:].replace('\n',' | '))
            left=MAX_CALLS-rec['llm_calls']
            body=[{'type':'text','text':(out or '(no output)')+f"\n[robot: {json.dumps(robot.state())}; model calls left {left}]"+(' Few calls left: verify if you have not, then call finish.' if left<=2 else '')}]
            for img,cap in imgs:body+=[{'type':'text','text':f'image: {cap}'},llm.image_block(img)]
            res.insert(0,{'type':'tool_result','tool_use_id':c['id'],'content':body,**({'is_error':True} if err else {})})
            msgs.append({'role':'user','content':res})
        v=robot._last_verify
        rec['verified']=v[0] if v else None
        rec['attempts']=[{'ok':bool(rec['claim']),'err':None,'evidence':f"end {rec['end']}: {rec.get('note','')}; last verify {v}"}]
        save=os.environ.get('DORA_CODEPOL_SAVE')
        if save and rec['claim'] and v and v[0] and rec['end']=='finish' and rec['llm_calls']<MAX_CALLS+2:
            s._debrief(msgs,task,save,rec)
        return s._close(rec,T0,sim0,rt0)
    def _close(s,rec,T0,sim0,rt0):
        import rtime
        rec['ok']=bool(rec['claim']);rec.update(sim_s=round(s.env.clock()-sim0,1),wall_s=round(time.time()-T0,1),llm_s=round(rec['llm_s'],1))
        rec['marks']=rtime.marks_rel(sim0,rtime.comp(rt0));rec['rt']=rtime.delta(rt0,rtime.snap());rec.update(rtime.summary(rec['rt'],s.env.clock()-sim0,s._hidden))
        return rec
    def _debrief(s,msgs,task,path,rec):
        """one extra call: package what worked as def skill(robot) (counted in llm_calls / tokens)"""
        msgs=msgs+[{'role':'user','content':[{'type':'text','text':DEBRIEF}]}]
        if msgs[-2]['role']=='assistant' and any(b.get('type')=='tool_use' for b in msgs[-2]['content']):
            tu=[b for b in msgs[-2]['content'] if b.get('type')=='tool_use']
            msgs[-1]['content']=[{'type':'tool_result','tool_use_id':b['id'],'content':'episode finished'} for b in tu]+msgs[-1]['content']
        _elide(msgs,keep=0)
        t=time.time()
        try:r=llm.messages(msgs,system=SYSTEM.format(timeout=CELL_TIMEOUT,calls=MAX_CALLS,api=API_DOC),tools=TOOLS,max_tokens=MAXTOK)
        except Exception as e:s.log('  debrief failed',repr(e)[:200]);return
        rec['llm_calls']+=1;rec['llm_s']+=time.time()-t
        txt=''.join(b.get('text','') for b in r.get('content',[]) if b.get('type')=='text')
        tu=[b for b in r.get('content',[]) if b.get('type')=='tool_use' and b.get('name')=='python']
        if tu:txt='```python\n'+str((tu[0].get('input') or {}).get('code',''))+'\n```'
        m=re.search(r'```(?:python)?\n(.*?)```',txt,re.S);code=(m.group(1) if m else txt).strip()
        try:check_code(code);ast.parse(code)
        except Exception as e:s.log('  debrief code refused',e);rec['debrief']='refused';return
        if 'def skill(' not in code:rec['debrief']='no skill()';return
        doc=re.search(r'"""(.*?)"""',code,re.S);lib=load_lib(path);k=_key(task)
        name=f"skill_{(s.task_id or re.sub('[^a-z]+','_',k)[:24]).strip('_')}"
        lib[k]={'name':name,'task':task,'doc':(doc.group(1).strip().splitlines()[0] if doc else '')[:200],'code':code,'t':time.time(),'seed_rec':rec.get('seed')}
        os.makedirs(os.path.dirname(os.path.abspath(path)),exist_ok=True)
        tmp=path+'.tmp';json.dump(lib,open(tmp,'w'),indent=1);os.replace(tmp,path)
        rec['debrief']='saved';s.log(f'  skill saved as {name} ({len(code)} chars)')

def _elide(msgs,keep=IMAGE_HISTORY):
    """keep images only in the first user message (the survey) and the last `keep` tool results that carry images"""
    seen=0
    for m in reversed(msgs[1:]):
        if m['role']!='user':continue
        has=False
        for b in m['content']:
            if b.get('type')=='tool_result' and isinstance(b.get('content'),list) and any(x.get('type')=='image' for x in b['content']):has=True
        if not has:continue
        seen+=1
        if seen>keep:
            for b in m['content']:
                if b.get('type')=='tool_result' and isinstance(b.get('content'),list):
                    b['content']=[x for x in b['content'] if x.get('type')!='image']+[{'type':'text','text':'[images dropped to bound context]'}]
