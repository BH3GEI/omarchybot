"""Regenerate hub/control/integration.patch against the CURRENT dora-control files (the repo moves fast).
  python3 hub/control/integration/make_patch.py   -> writes hub/control/integration.patch, applies nothing."""
import shutil,subprocess,tempfile,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
FILES=['client.py','bot.py','deploy.py','dance.py']
def edit(d):
    def rw(n,pairs):
        p=d/n;s=p.read_text()
        for old,new in pairs:
            if old not in s:sys.exit(f'{n}: anchor not found:\n{old}')
            s=s.replace(old,new,1)
        p.write_text(s)
    c=(d/'client.py').read_text();i=c.index('def start(bot,seconds=180):');j=c.index('def command(')
    (d/'client.py').write_text(c[:i]+'''HUB='~/hub-control/ctl.sh'
def start(bot,seconds=None):
    """hub-control: private dora 1.0.1 coordinator+daemon (ctl.sh up, idempotent), then the real-hardware flow
    detached under a fixed name (dora start --detach). No --stop-after: the flow lives until stop()."""
    r=remote(bot,f'{HUB} up >/dev/null && {HUB} start real {bot}',timeout=60)
    if r.returncode:raise RuntimeError(bot+': '+r.stderr.decode()[-800:]+r.stdout.decode()[-800:])
    return r.stdout.decode()
def stop(bot):
    """graceful: STOP event -> controller.stop() (wheels 0, arm hold) -> ports closed; SIGTERM after 5 s."""
    return remote(bot,f'{HUB} stop real',timeout=30).stdout.decode()
def status(bot):return remote(bot,f'{HUB} list').stdout.decode()

'''+c[j:])
    rw('bot.py',[("from client import api,command,camera,start\n","from client import api,command,camera,start,stop,status\n"),
        ("  bot.py up AB [seconds]        (re)start flow\n","  bot.py up AB                  start the hub-control flow (dora start --detach, name hubctl-real)\n  bot.py down AB                stop it (dora stop hubctl-real)      bot.py ls AB   dora list\n"),
        ("""    elif op=='up':each(a[1],lambda b:f"{b} pid {start(b,int(a[2]) if len(a)>2 else 1800).strip()}")""",
         """    elif op=='up':each(a[1],lambda b:f"{b} {start(b).strip()}")
    elif op=='down':each(a[1],lambda b:f"{b} {stop(b).strip()}")
    elif op=='ls':each(a[1],lambda b:f"{b}\\n{status(b).strip()}")""")])
    rw('deploy.py',[("if __name__=='__main__':","""def deploy_hub(bot):
    \"\"\"hub-control files -> ~/hub-control (+ builds the MCP server on the bot: heavy, only on an idle bot)\"\"\"
    import importlib.util
    spec=importlib.util.spec_from_file_location('hubdeploy',ROOT/'hub/control/deploy.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    m.deploy(bot,build=True)
if __name__=='__main__':"""),
        ("map(deploy,list(","map(deploy_hub if '--hub' in sys.argv else deploy,list(")])
    c=(d/'dance.py').read_text();i=c.index('import json,time,uuid,urllib.request');j=c.index('def J(')
    (d/'dance.py').write_text(c[:i]+'''import os,sys
sys.path.insert(0,os.path.expanduser('~/hub-control'))
from hub_client import Robot,Rejected
R=Robot()   # dora dynamic node `script`: commands -> controller/command_script, heartbeat-watched (no HTTP)
def pos():return R.joints()
def go(c,label):
    try:r=R.go(c)
    except Rejected as e:raise SystemExit(label+' REJECTED '+str(e))
    print(label,r['status'],R.joints(),flush=True)
'''+c[j:])
with tempfile.TemporaryDirectory() as t:
    a,b=Path(t,'a'),Path(t,'b');a.mkdir();b.mkdir()
    for f in FILES:shutil.copy(ROOT/f,a/f);shutil.copy(ROOT/f,b/f)
    edit(b)
    out=subprocess.run(['diff','-ru','a','b'],cwd=t,capture_output=True,text=True).stdout
    for f in FILES:compile((b/f).read_text(),f,'exec')
(ROOT/'hub/control/integration.patch').write_text(out);print('wrote',len(out.splitlines()),'lines')
