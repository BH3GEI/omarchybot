"""Operator e-stop over SSH, as a dora dynamic node (id `estop-cli`) of the running hub-control dataflow:
  python estop_cli.py stop | release
Goes estop-cli -> estop node -> controller, i.e. the same latch as the physical devices.
Env: DORA_DAEMON_LOCAL_LISTEN_PORT (ctl.sh exports it)."""
import sys,time,pyarrow as pa
from dora import Node
cmd=sys.argv[1] if len(sys.argv)>1 else ''
if cmd not in ('stop','release'):sys.exit(__doc__)
node=Node(node_id='estop-cli')
node.send_output('cmd',pa.array([cmd]))
time.sleep(0.3)   # let the daemon flush before the dynamic node disconnects
print('sent',cmd)
