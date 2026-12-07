"""First real-robot session on B: measurements that calibrate the twin and the harness. Runs ON the robot (the owner's
rule: all robot compute on the robot), with the gosim Python, from the repo checkout there:

    python3 remote.py B 'cd ~/dora-control && /home/HwHiAiUser/.conda/envs/gosim/bin/python harness/real_probe.py snap'

Steps (each is separate; the owner watches the robot, e-stop at hand):
  state    read only: joints, lease, controller status
  snap     read only: one wrist RGB-D frame at the present pose -> segmentation, Set-of-Mark image, segment table
  grip     gripper only: open, then close on nothing -> the 'empty' stall ticks (geom.GRIPPER['empty'])
  survey   arm motion through the controller gate: the harness's 4 look poses, segment each, then back to rest
Outputs go to harness/out/real/<stamp>-<step>.* on the robot; copy them back with remote.py.
No LLM call and no world model here (the Orange Pi has 3 usable cores)."""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np

def main():
    step=sys.argv[1] if len(sys.argv)>1 else 'state'
    from env import HttpEnv
    out=Path(__file__).parent/'out'/'real';out.mkdir(parents=True,exist_ok=True);stamp=time.strftime('%Y%m%d-%H%M%S')
    cam=None
    if step in('snap','survey'):
        import valve_bot;cam=valve_bot.Cam()
    env=HttpEnv(camera=cam)
    if step=='state':
        st=env.state();print(json.dumps({k:st.get(k) for k in ('hardware','lease','last_command')},indent=1,default=str)[:3000]);return
    from geom import Model,GRIPPER
    import perception as pc
    m=Model()
    def snap(tag):
        f=env.frame();segs,info=pc.segment(f,m)
        from PIL import Image
        Image.fromarray(pc.som(f,segs)).save(out/f'{stamp}-{tag}.jpg');np.save(out/f'{stamp}-{tag}-depth.npy',f.depth)
        table=pc.describe(segs);(out/f'{stamp}-{tag}.txt').write_text(json.dumps({'raw':f.raw,'intr':f.intr,'planes_z':info['planes_z']})+'\n'+table)
        print(f'[{tag}] {len(segs)} segments, planes {np.round(info["planes_z"],3).tolist()}\n{table}')
    if step=='snap':snap('snap');return
    from motion import Motion
    mo=Motion(env,m);mo.lease(60)
    if step=='grip':
        mo.gripper(GRIPPER['open']);env.wait(0.5);o=env.raw()['6']
        ticks,holding=mo.close();env.wait(0.3)
        print(json.dumps({'open':o,'closed_on_nothing':ticks,'holding_reported':holding,'GRIPPER_empty_now':GRIPPER['empty']}))
        mo.gripper(GRIPPER['open']);return
    if step=='survey':
        from router import SURVEY
        try:
            for k,(p,d) in enumerate(SURVEY):
                try:mo.look(p,d)
                except Exception as e:print('view skipped',k,e);continue
                snap(f'view{k}')
        finally:mo.rest()
        return
    raise SystemExit(f'unknown step {step}')
if __name__=='__main__':main()
