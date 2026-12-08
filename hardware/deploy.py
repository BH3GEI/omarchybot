"""Deploy only this isolated revision, validate flow; no existing services touched."""
import io,tarfile,concurrent.futures,json
from pathlib import Path
from remote import remote
ROOT=Path(__file__).resolve().parent
DEST='codex-dora-control-20261028'
PORTS={'A':('5B8E112751','5B79015830'),'B':('5B79015346','5B79016073')}   # (arm, base) serials; A base back on 5B79015830 after the 2026-12 reassembly (11-05: A base 5B79018143) (old: A 5B79016080/5B79015830, B 5B79014889/5B8E112713)
def deploy(bot):
    blob=io.BytesIO()
    with tarfile.open(fileobj=blob,mode='w') as t:
        for n in ['core.py','demo.py','kin.py','kinematics.py','hardware.py','runtime.py','gateway.py','camera.py','flow.yml']:t.add(ROOT/n,arcname=n)
    r=remote(bot,f'mkdir -p ~/{DEST}/demos; tar -xf - -C ~/{DEST}',blob.getvalue())
    if r.returncode:raise RuntimeError(r.stderr.decode())
    r=remote(bot,f'cd ~/{DEST} && /home/HwHiAiUser/.conda/envs/adora/bin/dora validate flow.yml')
    print(bot,r.returncode,r.stdout.decode(),r.stderr.decode())
if __name__=='__main__':
    import sys   # python3 deploy.py [A|B|AB]  (default AB) - deploy only to a bot that is free
    list(concurrent.futures.ThreadPoolExecutor().map(deploy,list(sys.argv[1] if len(sys.argv)>1 else 'AB')))
