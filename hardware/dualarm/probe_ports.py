"""Read-only: list every /dev/serial/by-id/*1a86* bus, ping IDs 1..11 and print what answers plus the EEPROM limits.
Never writes a register. usage: python3 probe_ports.py"""
import glob
import sts

for port in sorted(glob.glob('/dev/serial/by-id/usb-1a86_*')):
    serial = port.split('Serial_')[-1].split('-if')[0]
    try:
        with sts.Bus(port) as b:
            ids = [i for i in range(1, 12) if b.ping(i) is not None]
            kind = 'BASE (wheels 7-9, pan-tilt 10-11)' if ids and min(ids) >= 7 else 'ARM (1-6)' if set(range(1, 7)) <= set(ids) else '?'
            print(f'{serial}  {port}\n  ids {ids}  -> {kind}')
            for i in ids:
                if i <= 6: print(f'  id{i} pos {b.r2(i, sts.PRESENT_POS):4d}  limits {b.r2(i, sts.MIN_LIMIT)}..{b.r2(i, sts.MAX_LIMIT)}'
                                 f'  torque_on {b.r1(i, sts.TORQUE_ENABLE)}  torque_limit {b.r2(i, sts.TORQUE_LIMIT)}')
    except Exception as e:
        print(f'{serial}  {port}\n  error {e}')
