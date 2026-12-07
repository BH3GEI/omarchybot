"""SSH transport onto the bots, reached through an frp server with password auth.
Host: $DORA_FRP_HOST; ports: $DORA_PORT_A / $DORA_PORT_B. The password comes from $DORA_SSH_PASS or the gitignored
file .robot_ssh_pass next to this file, never from the repo."""
import subprocess,os
from pathlib import Path
FRP=os.environ.get('DORA_FRP_HOST','frp.example.com')
HOSTS={'A':int(os.environ.get('DORA_PORT_A',22)),'B':int(os.environ.get('DORA_PORT_B',22))}
def _pass():
    p=os.environ.get('DORA_SSH_PASS') or (Path(__file__).with_name('.robot_ssh_pass').read_text().strip() if Path(__file__).with_name('.robot_ssh_pass').exists() else None)
    if not p:raise RuntimeError('set DORA_SSH_PASS or write .robot_ssh_pass (robot SSH password)')
    return p
def ssh_base(bot):
    return ['ssh','-p',str(HOSTS[bot]),'-o','PubkeyAuthentication=no','-o','StrictHostKeyChecking=accept-new','-o','ConnectTimeout=10',
            '-o','ServerAliveInterval=30','-o','ControlPath=none','-o','LogLevel=ERROR','HwHiAiUser@'+FRP]
def remote(bot, command, data=None, timeout=30):
    # one sshpass+ssh per call (a ControlMaster started under sshpass never detaches cleanly)
    # occasional 'Permission denied' through frp (seen 2026-11-06): the command never ran, so retrying is safe
    for k in range(4):
        r=subprocess.run(['sshpass','-e']+ssh_base(bot)+[command],input=data,capture_output=True,timeout=timeout,env={**os.environ,'SSHPASS':_pass()})
        if not (r.returncode in (5,255) and b'Permission denied' in r.stderr):return r
        import time;time.sleep(2+2*k)
    return r
if __name__=='__main__':
    import sys
    r=remote(sys.argv[1],sys.argv[2],sys.stdin.buffer.read() if not sys.stdin.isatty() else None,timeout=600)
    sys.stdout.buffer.write(r.stdout);sys.stderr.buffer.write(r.stderr);sys.exit(r.returncode)
