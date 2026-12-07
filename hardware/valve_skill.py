"""Valve skill entry point (Mac side): push the on-robot programs to B (~/valve-skill) and run the sequence there
(approach -> align -> perceive -> pre-grasp -> grasp -> turn -> release -> verify), streaming its log; the closed loops
(depth, gripper stall, joint tracking) run on B. Frames/state end up in B:/tmp/valve-skill.
STATUS 2026-10-29: NOT verified - no run has closed the jaws on the lever yet; see skills/valve/attempts-001/README.md.
  python3 valve_skill.py [phases]     default 'all'; e.g. 'perceive2,pregrasp5,grasp5,release'"""
import sys,subprocess
from remote import remote,ssh_base
FILES=['valve_bot.py','valve_run.py','valve_calib.json','valve_log.py']
def push():
    for f in FILES:
        r=remote('B',f'mkdir -p ~/valve-skill && cat > ~/valve-skill/{f}',open(f,'rb').read())
        if r.returncode:raise RuntimeError(r.stderr.decode())
def run(phases='all'):
    push();b=ssh_base('B')
    p=subprocess.Popen(b[:1]+['-o','ControlMaster=no']+b[1:]+[f'cd ~/valve-skill && ~/.venvs/orbbec-cam/bin/python -u valve_run.py {phases} 2>&1'],stdout=subprocess.PIPE,stdin=subprocess.DEVNULL)
    for line in p.stdout:
        l=line.decode(errors='replace')
        if l[:1].isdigit() or 'Error' in l:print(l,end='',flush=True)   # skip Orbbec SDK chatter
    return p.wait()
if __name__=='__main__':sys.exit(run(sys.argv[1] if len(sys.argv)>1 else 'all'))
