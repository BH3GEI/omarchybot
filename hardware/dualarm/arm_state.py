"""Read (and optionally release) both arms. usage:
  python3 arm_state.py              read pos / EEPROM limits / load / temp / volt / status / torque / torque limit, 12 servos
  python3 arm_state.py --torque-off write TORQUE_ENABLE=0 on all 12 (gripper first, shoulder last), then read back
The chassis bus is never opened."""
import sys, os, time
import sts

PORTS = {'A': os.environ.get('ARM_A_PORT', '/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B8E112751-if00'),
         'B': os.environ.get('ARM_B_PORT', '/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79015346-if00')}
off = '--torque-off' in sys.argv
for k, p in PORTS.items():
    with sts.Bus(p) as b:
        if off:
            for i in (6, 5, 4, 3, 2, 1): b.w1(i, sts.TORQUE_ENABLE, 0)
            time.sleep(0.3)
        for i in range(1, 7): print(k, i, b.state(i))
