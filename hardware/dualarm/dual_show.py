"""Dual-arm continuous demo (arm A + arm B on one robot). The chassis bus is never opened.

usage: python3 dual_show.py SECONDS SCALE PERIOD [ARMS]
  SECONDS  total run time incl. 3 s ramp-in and 3 s ramp-out, e.g. 600
  SCALE    amplitude factor 0..1 (0.4 for the first trial, 1.0 for the show)
  PERIOD   seconds per cycle, e.g. 12
  ARMS     AB (default), A or B
env: ARM_A_PORT / ARM_B_PORT override the /dev/serial/by-id paths below.

Motion: every joint moves around the pose read at start (the folded rest pose), offsets in raw ticks, clamped to the
EEPROM limits minus 15 ticks. B runs half a cycle behind A. A joint with amplitude 0 is held still at its start pose.
Stops (smooth 2 s ramp back to the start pose, then TORQUE_ENABLE=0 on all used servos, TORQUE_LIMIT restored):
  temperature >= TMAX or voltage < VMIN, confirmed by 3 immediate re-reads (median), 3 seconds in a row
  status register != 0, 2 seconds in a row
  |load| > LMAX (j2 > L2MAX), 3 control ticks in a row
  tracking error > 200 ticks on joints 1-4 for 15 control ticks
  SIGINT / SIGTERM, or the file /tmp/dora_stop appearing
Log: one JSON line per second to /tmp/dualshow.log, summary JSON on stdout at the end."""
import sys, os, time, json, math, fcntl, signal
import sts

PORTS = {'A': os.environ.get('ARM_A_PORT', '/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B8E112751-if00'),
         'B': os.environ.get('ARM_B_PORT', '/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79015346-if00')}
DUR, SC, PER = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
ARMS = sys.argv[4] if len(sys.argv) > 4 else 'AB'
# amplitude in raw ticks (11.4 ticks/deg). B j3 (elbow) and j5 (wrist roll) stall at the torque limit on our B arm: 0 = held
AMP = {'A': {1: 250, 2: 120, 3: 150, 4: 600, 5: 500, 6: 450},
       'B': {1: 200, 2: 120, 3: 0, 4: 600, 5: 0, 6: 450}}
PHASE = {'A': 0.0, 'B': math.pi}
TLIM = {1: 120, 2: 220, 3: 180, 4: 120, 5: 120, 6: 500}   # TORQUE_LIMIT used while running (0.1 % units)
TMAX, VMIN, LMAX, L2MAX = 55, 105, 600, 350              # deg C, 0.1 V, 0.1 %, 0.1 %
RAMP, HZ, IDS = 3.0, 20, range(1, 7)

lock = open('/tmp/newbot_arm.lock', 'w')                  # one arm controller at a time
try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError: sys.exit('ARM BUSY: another controller holds /tmp/newbot_arm.lock')
LOG = open('/tmp/dualshow.log', 'a')
def log(**k): k['t'] = round(time.time(), 2); LOG.write(json.dumps(k) + '\n'); LOG.flush()
stop = {'why': None}
def on_sig(*a): stop['why'] = stop['why'] or 'signal'
signal.signal(signal.SIGINT, on_sig); signal.signal(signal.SIGTERM, on_sig)

bus = {k: sts.Bus(PORTS[k]).__enter__() for k in ARMS}
s0 = {k: {i: dict(pos=bus[k].r2(i, sts.PRESENT_POS), lo=bus[k].r2(i, sts.MIN_LIMIT), hi=bus[k].r2(i, sts.MAX_LIMIT),
                  tlimit=bus[k].r2(i, sts.TORQUE_LIMIT)) for i in IDS} for k in ARMS}
base = {k: {i: s0[k][i]['pos'] for i in IDS} for k in ARMS}


def pose(k, t, a):
    """goal ticks for arm k at time t, ramp factor a (0..1)"""
    w = 2 * math.pi * t / PER + PHASE[k]; w0 = 2 * math.pi * t / PER
    h = lambda x: (1 - math.cos(x)) / 2                      # 0..1..0, zero slope at the rest pose
    A = AMP[k]
    j1 = A[1] * math.sin(w0) if k == 'A' else A[1] * h(w0)   # B j1 rests on its EEPROM minimum: one-sided swing
    d = {1: j1, 2: A[2] * h(w), 3: -A[3] * h(w), 4: A[4] * h(w), 5: A[5] * math.sin(2 * w), 6: A[6] * h(3 * w)}
    g = {}
    for i in IDS:
        off = a * SC * d[i]
        g[i] = int(min(max(base[k][i] + off, s0[k][i]['lo'] + 15), s0[k][i]['hi'] - 15)) if abs(off) > 0.5 else base[k][i]
    return g


log(ev='start', arms=ARMS, base=base, dur=DUR, sc=SC, per=PER, tlimit0={k: {i: s0[k][i]['tlimit'] for i in IDS} for k in ARMS},
    limits={k: {i: (s0[k][i]['lo'], s0[k][i]['hi']) for i in IDS} for k in ARMS})
for k in ARMS:
    for i in IDS:
        bus[k].w2(i, sts.GOAL_POS, base[k][i]); bus[k].w2(i, sts.GOAL_SPEED, 1500); bus[k].w1(i, sts.ACC, 30)
        bus[k].w2(i, sts.TORQUE_LIMIT, TLIM[i])
    for i in IDS: bus[k].w1(i, sts.TORQUE_ENABLE, 1)
time.sleep(0.4)

hot = lowv = erc = bad = trk = n = 0; a = 0.0; tend = None; last_slow = 0; t0 = time.time()
mx = dict(temps=[], volts=[], err=0, load={k: {i: 0 for i in IDS} for k in ARMS}, rng={k: {i: [9999, 0] for i in IDS} for k in ARMS})
try:
    while True:
        now = time.time() - t0
        if stop['why'] is None and os.path.exists('/tmp/dora_stop'): stop['why'] = 'stopfile'
        if stop['why'] is None and now >= DUR - RAMP: stop['why'] = 'done'
        if stop['why'] and tend is None: tend = now; a_end = a
        a = min(1.0, now / RAMP) if tend is None else max(0.0, a_end * (1 - (now - tend) / (RAMP if stop['why'] == 'done' else 2.0)))
        over = far = False; ld = {}; pp = {}; g = {}
        for k in ARMS:
            g[k] = pose(k, now, a)
            for i in IDS: bus[k].w2(i, sts.GOAL_POS, g[k][i])
            ld[k] = {i: sts.signed(bus[k].r2(i, sts.PRESENT_LOAD), 10) for i in IDS}
            pp[k] = {i: bus[k].r2(i, sts.PRESENT_POS) for i in IDS}
            for i in IDS:
                mx['load'][k][i] = max(mx['load'][k][i], abs(ld[k][i]))
                r = mx['rng'][k][i]; r[0] = min(r[0], pp[k][i]); r[1] = max(r[1], pp[k][i])
            over |= any(abs(v) > LMAX for v in ld[k].values()) or abs(ld[k][2]) > L2MAX
            far |= any(abs(pp[k][i] - g[k][i]) > 200 for i in (1, 2, 3, 4))
        bad = bad + 1 if over else 0
        trk = trk + 1 if far else 0
        if time.time() - last_slow > 1.0:                     # 1 Hz: temperature, voltage, status of all servos
            last_slow = time.time()
            tp = {k: {i: bus[k].r1(i, sts.PRESENT_TEMP) for i in IDS} for k in ARMS}
            vv = {k: {i: bus[k].r1(i, sts.PRESENT_VOLT) for i in IDS} for k in ARMS}
            er = {k: {i: bus[k].r1(i, sts.STATUS) for i in IDS} for k in ARMS}
            raw = json.dumps(dict(temp=tp, volt=vv))
            for k in ARMS:                                    # confirm out-of-range reads (register glitches)
                for i in IDS:
                    if tp[k][i] >= TMAX: tp[k][i] = sorted(bus[k].r1(i, sts.PRESENT_TEMP) for _ in range(3))[1]
                    if vv[k][i] < VMIN: vv[k][i] = sorted(bus[k].r1(i, sts.PRESENT_VOLT) for _ in range(3))[1]
            allt = [x for k in ARMS for x in tp[k].values()]; allv = [x for k in ARMS for x in vv[k].values()]
            alle = [x for k in ARMS for x in er[k].values()]
            mx['temps'].append(max(allt)); mx['volts'].append(sorted(allv)[len(allv) // 2]); mx['err'] |= max(alle)
            log(ev='tick', s=round(now, 1), a=round(a, 2), goal=g, pos=pp, load=ld, temp=tp, volt=vv, err=er)
            if raw != json.dumps(dict(temp=tp, volt=vv)): log(ev='glitch_filtered', raw=json.loads(raw))
            if tend is None:
                hot = hot + 1 if max(allt) >= TMAX else 0
                lowv = lowv + 1 if min(allv) < VMIN else 0
                erc = erc + 1 if any(alle) else 0
                if hot >= 3: stop['why'] = f'temp {tp}'
                elif lowv >= 3: stop['why'] = f'volt {vv}'
                elif erc >= 2: stop['why'] = f'status {er}'
        if tend is None and bad >= 3: stop['why'] = f'load {ld}'
        if tend is None and trk >= 15: stop['why'] = f'tracking goal {g} pos {pp}'
        if tend is not None and a <= 0: break
        n += 1
        time.sleep(max(0, 1 / HZ - 0.02))
finally:
    for k in ARMS:
        for i in IDS: bus[k].w2(i, sts.GOAL_POS, base[k][i])
    t1 = time.time()
    while time.time() - t1 < 4 and any(abs(bus[k].r2(i, sts.PRESENT_POS) - base[k][i]) > 30 for k in ARMS for i in (1, 2, 3, 4)):
        time.sleep(0.1)
    time.sleep(0.3)
    for k in ARMS:
        for i in (6, 5, 4, 3, 2, 1): bus[k].w1(i, sts.TORQUE_ENABLE, 0)
        for i in IDS: bus[k].w2(i, sts.TORQUE_LIMIT, s0[k][i]['tlimit'])
    time.sleep(0.5)
    fin = {k: {i: dict(pos=bus[k].r2(i, sts.PRESENT_POS), temp=bus[k].r1(i, sts.PRESENT_TEMP), volt=bus[k].r1(i, sts.PRESENT_VOLT),
                       err=bus[k].r1(i, sts.STATUS), torque=bus[k].r1(i, sts.TORQUE_ENABLE)) for i in IDS} for k in ARMS}
    ts, vs = sorted(mx['temps']), sorted(mx['volts'])
    r = dict(ev='end', why=stop['why'], secs=round(time.time() - t0, 1), cycles=round((time.time() - t0) / PER, 1), ticks=n,
             max_temp=ts[-1] if ts else None, volt_median=vs[len(vs) // 2] if vs else None, status_or=mx['err'],
             max_load=mx['load'], range=mx['rng'], base=base, final=fin)
    log(**r); print(json.dumps(r))
    for k in ARMS: bus[k].__exit__()
