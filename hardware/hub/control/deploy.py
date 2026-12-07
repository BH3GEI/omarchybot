"""Copy hub-control to ~/hub-control on a bot (no restart, no hardware). Shared modules (core, kin, kinematics,
hardware, camera) are copied unchanged from dora-control/. The MCP server binary is built on the bot:
  python3 hub/control/deploy.py B [--build]"""
import io,sys,tarfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from remote import remote
OWN=['controller.py','supervisor.py','tools.py','estop.py','estop_cli.py','fakehw.py','fakecam.py','hub_client.py',
     'mcp.yml','flow.yml','flow-sim.yml','ctl.sh','examples/pump_dynamic.py','tests/test_control.py','tests/e2e_sim.py','tunnel.sh',
     'mcp-server/Cargo.toml','mcp-server/Cargo.lock']+['mcp-server/src/'+p.name for p in (HERE/'mcp-server/src').glob('*.rs')]
SHARED=['core.py','demo.py','kin.py','kinematics.py','hardware.py','camera.py','gateway.py']
def deploy(bot,build=False):
    b=io.BytesIO()
    with tarfile.open(fileobj=b,mode='w',format=tarfile.USTAR_FORMAT) as t:
        for n in OWN:t.add(HERE/n,arcname=n)
        for n in SHARED:t.add(ROOT/n,arcname=n)
    r=remote(bot,'mkdir -p ~/hub-control && tar -xf - -C ~/hub-control && chmod +x ~/hub-control/ctl.sh && echo deployed',b.getvalue())
    print(bot,r.stdout.decode().strip(),r.stderr.decode()[-300:])
    if build:
        r=remote(bot,'cd ~/hub-control/mcp-server && nice -n 19 ~/.cargo/bin/cargo build --release --locked -j 2 2>&1 | tail -2',timeout=7200)
        print(r.stdout.decode())
if __name__=='__main__':deploy(sys.argv[1],'--build' in sys.argv)
