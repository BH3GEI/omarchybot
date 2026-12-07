"""Run a flow for N seconds and report per-node CPU (% of one core), system CPU, RSS and disk growth.
usage: measure.py flow_test.yml SECONDS DATA_ROOT [dora-binary]   (run on the bot, from this directory)
Writes measure-<flow>.json next to the flow.
"""
import json, os, subprocess, sys, time

flow, secs, root = sys.argv[1], int(sys.argv[2]), os.path.expanduser(sys.argv[3])
dora = sys.argv[4] if len(sys.argv) > 4 else os.path.expanduser('~/.conda/envs/adora/bin/dora')
HZ = os.sysconf('SC_CLK_TCK'); NODES = ('synth.py', 'recorder.py', 'video.py', 'replay.py', 'check_replay.py', 'tap.py')


def du(p):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(p) for f in fs) if os.path.exists(p) else 0


def procs():
    out = {}
    for pid in os.listdir('/proc'):
        if not pid.isdigit(): continue
        try:
            cmd = open(f'/proc/{pid}/cmdline', 'rb').read().split(b'\0')
            name = next((os.path.basename(c.decode()) for c in cmd if os.path.basename(c.decode()) in NODES), None)
            if name:
                st = open(f'/proc/{pid}/stat').read().rsplit(')', 1)[1].split()
                rss = int(open(f'/proc/{pid}/statm').read().split()[1]) * os.sysconf('SC_PAGE_SIZE')
                out[name] = (int(st[11]) + int(st[12]), rss)
        except (OSError, StopIteration): pass
    return out


def cpu():
    v = list(map(int, open('/proc/stat').readline().split()[1:])); return sum(v), v[3] + v[4]


d0 = du(root); log = open(flow + '.measure.log', 'w')
p = subprocess.Popen([dora, 'run', flow, '--stop-after', f'{secs}s'], stdout=log, stderr=subprocess.STDOUT)
time.sleep(15)  # warm-up: exclude node start-up (imports, x264 init)
a, t_a, c_a, d_a = procs(), time.time(), cpu(), du(root); peak = {}
while p.poll() is None and time.time() - t_a < secs - 25:
    time.sleep(5)
    for k, (_, r) in procs().items(): peak[k] = max(peak.get(k, 0), r)
b, t_b, c_b, d_b = procs(), time.time(), cpu(), du(root)
p.wait()
dt = t_b - t_a
res = {'flow': flow, 'window_s': round(dt, 1), 'ncpu': os.cpu_count(),
       'node_cpu_pct_of_one_core': {k: round(100 * (b[k][0] - a[k][0]) / HZ / dt, 1) for k in b if k in a},
       'node_peak_rss_mb': {k: round(v / 2**20) for k, v in peak.items()},
       'system_cpu_busy_pct_all_cores': round(100 * (1 - (c_b[1] - c_a[1]) / (c_b[0] - c_a[0])), 1),
       'disk_bytes_window': d_b - d_a, 'disk_mb_per_hour': round((d_b - d_a) / dt * 3600 / 2**20, 1),
       'disk_total_bytes': du(root) - d0, 'loadavg': open('/proc/loadavg').read().split()[:3]}
json.dump(res, open(f'measure-{os.path.basename(flow)}.json', 'w'), indent=1); print(json.dumps(res, indent=1))
