"""Runs ON a bot: read-only lerobot calibration/position probe (no writes, no torque change)."""
import os,sys
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from aisle.nodes.dorabot_arm import observation_to_q, CALIBRATION_ID
r=SO101Follower(SO101FollowerConfig(port=sys.argv[1],cameras={},use_degrees=True,disable_torque_on_disconnect=False,calibration_dir=__import__("pathlib").Path(os.path.expanduser("~/.aisle/calib")),id=CALIBRATION_ID))
r.bus.connect(handshake=False) if 'handshake' in r.bus.connect.__code__.co_varnames else r.bus.connect()
print("is_calibrated",r.bus.is_calibrated,flush=True)
print("raw",r.bus.sync_read("Present_Position",normalize=False),flush=True)
obs={f"{k}.pos":v for k,v in r.bus.sync_read("Present_Position").items()}
print("deg/pct",{k:round(v,1) for k,v in obs.items()})
print("q_rad",[round(float(x),3) for x in observation_to_q(obs)])
print("torque",r.bus.sync_read("Torque_Enable",normalize=False))
r.bus.port_handler.closePort()
