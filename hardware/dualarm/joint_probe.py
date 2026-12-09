"""Does one joint move? Small, low-torque test before a show. usage: python3 joint_probe.py A|B ID DELTA
Enables torque on that one servo only (TORQUE_LIMIT 200 = 20 %), sets GOAL = start + DELTA (|DELTA| <= 150 ticks),
watches 2 s, goes back to the start pose, torque off, TORQUE_LIMIT restored.
Verdict: MOVES if it got within 30 ticks of the goal; STALLED if it moved < 25 % of DELTA while |load| sat at the limit
(mechanical block, cable, or wrong limits: do not push harder, leave that joint out of the show)."""
import sys, os, time
import sts

PORTS = {'A': os.environ.get('ARM_A_PORT', '/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B8E112751-if00'),
         'B': os.environ.get('ARM_B_PORT', '/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79015346-if00')}
arm, i, d = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
assert 1 <= i <= 6 and abs(d) <= 150
with sts.Bus(PORTS[arm]) as b:
    p0, lo, hi, tl0, tq0 = b.r2(i, sts.PRESENT_POS), b.r2(i, sts.MIN_LIMIT), b.r2(i, sts.MAX_LIMIT), b.r2(i, sts.TORQUE_LIMIT), b.r1(i, sts.TORQUE_ENABLE)
    goal = min(max(p0 + d, lo + 15), hi - 15)
    peak = 0
    try:
        b.w2(i, sts.GOAL_POS, p0); b.w2(i, sts.GOAL_SPEED, 300); b.w1(i, sts.ACC, 20); b.w2(i, sts.TORQUE_LIMIT, 200)
        b.w1(i, sts.TORQUE_ENABLE, 1); time.sleep(0.2)
        b.w2(i, sts.GOAL_POS, goal); t = time.time()
        while time.time() - t < 2:
            p = b.r2(i, sts.PRESENT_POS); peak = max(peak, abs(sts.signed(b.r2(i, sts.PRESENT_LOAD), 10)))
            if abs(p - goal) <= 30: break
            time.sleep(0.05)
    finally:
        b.w2(i, sts.GOAL_POS, p0); time.sleep(1.0)
        b.w1(i, sts.TORQUE_ENABLE, tq0); b.w2(i, sts.TORQUE_LIMIT, tl0)
    moved = p - p0
    verdict = 'MOVES' if abs(p - goal) <= 30 else 'STALLED' if abs(moved) < 0.25 * abs(goal - p0) and peak >= 180 else 'SLOW/PARTIAL'
    print(f'{arm} j{i}: start {p0} goal {goal} reached {p} (moved {moved:+d})  peak |load| {peak}/200  -> {verdict}')
