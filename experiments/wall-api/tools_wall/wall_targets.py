"""Round 2: floor-origin frame (base_link xy, z measured from the floor). For several targets: IK the TCP above/behind
the target, render head+wrist, then (call step) send 3x per target and measure whether the trajectory approaches it."""
import sys,json,os,time,pathlib,math
OUT=pathlib.Path('out/wall2');OUT.mkdir(parents=True,exist_ok=True)
TARGETS={'mug':('kitchenware_mug','pick up the black mug'),'can':('food_can','pick up the soup can'),
         'duck':('duck','pick up the purple duck'),'screwdriver':('handTool','pick up the screwdriver')}
def rpy_of(R):
    import numpy as np
    return [float(np.arctan2(R[2,1],R[2,2])),float(-np.arcsin(R[2,0])),float(np.arctan2(R[1,0],R[0,0]))]
def render():
    import numpy as np,mujoco
    sys.path.insert(0,'sim');sys.path.insert(0,'.')
    from server import Twin
    from PIL import Image
    meta={}
    for name,(key,instr) in TARGETS.items():
        t=Twin('tabletop',1000,error='none');m,d=t.m,t.d
        raw={k:int(round(t.q2raw(k,d.qpos[t.qadr[int(k)-1]]))) for k in t.servo}
        b=m.body('base_link').id;Rb=d.xmat[b].reshape(3,3);zb=float(d.xpos[b][2])
        bid=[i for i in range(m.nbody) if key in m.body(i).name][0]
        pt=Rb.T@(d.xpos[bid]-d.xpos[b]);tgt=None;err=None
        for back in (0.06,0.09,0.12):
            for dz in (0.10,0.14,0.18):
                x=pt+np.array([-back,0,dz]);x[2]=max(x[2],0.06)
                try:tgt=t.arm.ik(x,raw,pitch=1.0);break
                except ValueError as e:err=str(e)
            if tgt:break
        if not tgt:print(name,'no IK',err);continue
        raw={**raw,**tgt}
        for k,v in raw.items():
            q=t.raw2q(k,v);d.qpos[t.qadr[int(k)-1]]=q;d.ctrl[t.aid[int(k)-1]]=q
        for _ in range(300):mujoco.mj_step(m,d)
        for cam in ('head','wrist'):
            rgb,_,_=t.images(cam);Image.fromarray(rgb).save(OUT/f'{name}_{cam}.jpg',quality=90)
        s=m.site('tcp').id;p=Rb.T@(d.site_xpos[s]-d.xpos[b]);R=Rb.T@d.site_xmat[s].reshape(3,3)
        sh=np.array([0,0,zb])   # floor-origin frame
        meta[name]=dict(instruction=instr,position=(p+sh).tolist(),rotation_rpy=rpy_of(R),target=(pt+sh).tolist(),base_height=zb)
        print(name,json.dumps(meta[name]))
    (OUT/'meta.json').write_text(json.dumps(meta,indent=1))
def call():
    import msgpack,msgpack_numpy,websockets.sync.client,numpy as np
    msgpack_numpy.patch();meta=json.loads((OUT/'meta.json').read_text());res={}
    with websockets.sync.client.connect('wss://maas-api.x2robot.com/v1/vla/wallx',additional_headers={'Authorization':'Bearer '+os.environ['WALLX_API_KEY']},max_size=None,open_timeout=30) as ws:
        msgpack.unpackb(ws.recv());print('X-Request-ID',ws.response.headers.get('X-Request-ID'))
        for name,mt in meta.items():
            img={'front':(OUT/f'{name}_head.jpg').read_bytes(),'right_wrist':(OUT/f'{name}_wrist.jpg').read_bytes()}
            p0=np.array(mt['position']);T=np.array(mt['target'])
            for rep in range(3):
                pl={'embodiment':'franka','instruction':mt['instruction'],'observation':{'images':img,'state':{'right_ee':dict(position=p0.tolist(),rotation_rpy=mt['rotation_rpy'],gripper=0.0)}}}
                t=time.time();ws.send(msgpack.packb(pl));r=msgpack.unpackb(ws.recv());dt=time.time()-t
                if 'error' in r:print(name,rep,'ERROR',r['error']);continue
                a=r['actions']['right_ee'];P=np.array(a['position']);G=np.array(a['gripper'])
                d0=float(np.linalg.norm(p0-T));dl=float(np.linalg.norm(P[-1]-T));dmin=float(np.linalg.norm(P-T,axis=1).min())
                cos=float(np.dot(P[-1]-p0,T-p0)/(np.linalg.norm(P[-1]-p0)*np.linalg.norm(T-p0)+1e-9))
                warn=[w.get('code') for w in r.get('input_warnings',[])];use=r.get('usage')
                print(f'{name} {rep} rtt={dt:.2f} infer={r.get("server_timing",{}).get("infer_ms",0):.0f}ms d0={d0:.3f} dlast={dl:.3f} dmin={dmin:.3f} cos={cos:+.2f} dz={P[-1][2]-p0[2]:+.3f} grip={G.max():.2f} warn={warn} usage={use}')
                res[f'{name}{rep}']=dict(rtt=dt,d0=d0,dlast=dl,dmin=dmin,cos=cos,position=P.tolist(),gripper=G.tolist(),warn=warn,usage=use,
                    extra={k:str(v)[:500] for k,v in r.items() if k not in('actions',)})
    (OUT/'responses.json').write_text(json.dumps(res,indent=1))
def render_center():
    import numpy as np,mujoco
    sys.path.insert(0,'sim');sys.path.insert(0,'.')
    from server import Twin
    from PIL import Image
    t=Twin('tabletop',1000,error='none');m,d=t.m,t.d
    raw={k:int(round(t.q2raw(k,d.qpos[t.qadr[int(k)-1]]))) for k in t.servo}
    b=m.body('base_link').id;Rb=d.xmat[b].reshape(3,3);zb=float(d.xpos[b][2]);sh=np.array([0,0,zb])
    tg={n:(Rb.T@(d.xpos[[i for i in range(m.nbody) if k in m.body(i).name][0]]-d.xpos[b])+sh).tolist() for n,(k,_) in TARGETS.items()}
    raw={**raw,**t.arm.ik([0.24,0.0,0.08],raw,pitch=1.0)}
    for k,v in raw.items():
        q=t.raw2q(k,v);d.qpos[t.qadr[int(k)-1]]=q;d.ctrl[t.aid[int(k)-1]]=q
    for _ in range(300):mujoco.mj_step(m,d)
    for cam in ('head','wrist'):
        rgb,_,_=t.images(cam);Image.fromarray(rgb).save(OUT/f'center_{cam}.jpg',quality=90)
    s=m.site('tcp').id;p=Rb.T@(d.site_xpos[s]-d.xpos[b])+sh;R=Rb.T@d.site_xmat[s].reshape(3,3)
    mt=dict(position=p.tolist(),rotation_rpy=rpy_of(R),targets=tg);(OUT/'center.json').write_text(json.dumps(mt,indent=1));print(json.dumps(mt))
def call_center():
    import msgpack,msgpack_numpy,websockets.sync.client,numpy as np
    msgpack_numpy.patch();mt=json.loads((OUT/'center.json').read_text());res={}
    img={'front':(OUT/'center_head.jpg').read_bytes(),'right_wrist':(OUT/'center_wrist.jpg').read_bytes()};p0=np.array(mt['position'])
    with websockets.sync.client.connect('wss://maas-api.x2robot.com/v1/vla/wallx',additional_headers={'Authorization':'Bearer '+os.environ['WALLX_API_KEY']},max_size=None,open_timeout=30) as ws:
        msgpack.unpackb(ws.recv())
        for name,(_,instr) in TARGETS.items():
            T=np.array(mt['targets'][name])
            for rep in range(3):
                pl={'embodiment':'franka','instruction':instr,'observation':{'images':img,'state':{'right_ee':dict(position=p0.tolist(),rotation_rpy=mt['rotation_rpy'],gripper=0.0)}}}
                t=time.time();ws.send(msgpack.packb(pl));r=msgpack.unpackb(ws.recv());dt=time.time()-t
                P=np.array(r['actions']['right_ee']['position']);mv=P[-1]-p0;need=T-p0
                cxy=float(np.dot(mv[:2],need[:2])/(np.linalg.norm(mv[:2])*np.linalg.norm(need[:2])+1e-9))
                dists={n:round(float(np.linalg.norm(P[-1]-np.array(v))),3) for n,v in mt['targets'].items()}
                print(f'{name} {rep} rtt={dt:.2f} move={mv.round(3)} need={need.round(3)} cos_xy={cxy:+.2f} nearest_end={min(dists,key=dists.get)} usage={r.get("usage",{}).get("total_tokens")} warn={[w.get("code") for w in r.get("input_warnings",[])]}')
                res[f'{name}{rep}']=dict(rtt=dt,move=mv.tolist(),need=need.tolist(),cos_xy=cxy,dists=dists,position=P.tolist())
    (OUT/'center_responses.json').write_text(json.dumps(res,indent=1))
{'render':render,'call':call,'render_center':render_center,'call_center':call_center}[sys.argv[1]]()
