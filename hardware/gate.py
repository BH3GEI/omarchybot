#!/usr/bin/env python3
"""gate.py BOT CANDIDATE BASELINE [CONTROL] [--alpha 0.05]: may CANDIDATE replace BASELINE on the robot?

Reads data/real/<bot>/judge.jsonl (judge.py run) and groups episodes by the 'version' each attempt was run with
(episode meta 'version'; episodes without one count as 'v0'). Run the versions interleaved in the same hours, so light,
lever position and battery are the same for all of them (never compare a night batch with a day batch).

Passes only if all of these hold:
  1. the judge is certified (data/real/<bot>/judge_cert.json written by `judge.py certify ... > judge_cert.json`, certified=true);
  2. CANDIDATE succeeds more often than BASELINE, one-sided Fisher exact test p < alpha;
  3. CANDIDATE is not worse than CONTROL (the simplest thing that could explain the gain, e.g. the same code with only a
     longer cooldown), same test the other way round must NOT be significant.
Rule from the Qwen experiment: a change that does not beat the plain control is not an improvement.
Then a person approves, it goes to one robot, then all; a worse live rate rolls it back (same test, reversed).
"""
import sys, json, math
from pathlib import Path
HERE = Path(__file__).resolve().parent


def fisher_greater(a_s, a_n, b_s, b_n):
    """P(X >= a_s) for A's successes under H0 (same rate), hypergeometric; small p = A better than B"""
    N, K, n = a_n + b_n, a_s + b_s, a_n
    tot = math.comb(N, n)
    return sum(math.comb(K, k) * math.comb(N - K, n - k) for k in range(a_s, min(K, n) + 1)) / tot


def main(a):
    if len(a) < 3:
        sys.exit(__doc__)
    alpha = float(a[a.index('--alpha') + 1]) if '--alpha' in a else 0.05
    a = [x for i, x in enumerate(a) if not (x == '--alpha' or (i > 0 and a[i - 1] == '--alpha'))]
    bot, cand, base = a[0], a[1], a[2]
    ctrl = a[3] if len(a) > 3 else None
    import os
    d = HERE / 'data' / os.environ.get('DORA_DATA', 'real') / bot
    rows = [json.loads(l) for l in (d / 'judge.jsonl').read_text().splitlines()]
    import numpy as np
    S = {}
    for r in rows:
        if r['verdict'] not in ('success', 'failure'):
            continue
        meta = json.loads(str(np.load(HERE / r['file'], allow_pickle=True)['meta']))
        v = meta.get('version', 'v0')
        s, n = S.get(v, (0, 0))
        S[v] = (s + (r['verdict'] == 'success'), n + 1)
    cert = d / 'judge_cert.json'
    ok_cert = cert.exists() and json.loads(cert.read_text()).get('certified') is True
    out = {'versions': {v: {'success': s, 'n': n, 'rate': round(s / n, 3)} for v, (s, n) in S.items()},
           'judge_certified': ok_cert}
    cs, cn = S.get(cand, (0, 0))
    bs, bn = S.get(base, (0, 0))
    out['p_candidate_better_than_baseline'] = round(fisher_greater(cs, cn, bs, bn), 4) if cn and bn else None
    passed = ok_cert and out['p_candidate_better_than_baseline'] is not None and out['p_candidate_better_than_baseline'] < alpha
    if ctrl:
        ks, kn = S.get(ctrl, (0, 0))
        p_ctrl = round(fisher_greater(ks, kn, cs, cn), 4) if kn and cn else None
        out['p_control_better_than_candidate'] = p_ctrl
        passed = passed and p_ctrl is not None and p_ctrl >= alpha
    out['pass'] = bool(passed)
    print(json.dumps(out, ensure_ascii=False))
    sys.exit(0 if passed else 1)


if __name__ == '__main__':
    main(sys.argv[1:])
