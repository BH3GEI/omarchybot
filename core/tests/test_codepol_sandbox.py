"""sandbox of harness/codepol.py, no simulator: python tests/test_codepol_sandbox.py"""
import sys,os
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R/'harness'),str(R.parent/'sim'),str(R)]
os.environ.setdefault('DORA_LLM_BASE','http://127.0.0.1:9');os.environ.setdefault('DORA_LLM_KEY','x')
import codepol as CP

class FakeRobot:
    def ping(s):return 'pong'
K=CP.Kernel(FakeRobot())
cases=[   # (code, expected error kind or None, substring expected in output)
 ("x=3\nprint(x*2)",None,'6'),
 ("x+1",None,'4'),                                   # persistent namespace + trailing expression
 ("def f(a):return a*a\nf(5)",None,'25'),
 ("import numpy as np\nnp.linalg.norm([3,4])",None,'5.0'),
 ("import math\nmath.sqrt(16)",None,'4.0'),
 ("robot.ping()",None,'pong'),
 ("import os",'refused','only'),
 ("from math import sqrt",'refused','only'),
 ("open('/etc/passwd')",'error','NameError'),
 ("__import__('os')",'refused','not allowed'),
 ("robot.__class__",'refused','not allowed'),
 ("(1).__class__.__bases__",'refused','not allowed'),
 ("'{0.__class__}'.format(1)",'refused','not allowed'),
 ("np.load('x.npy')",'refused','not allowed'),
 ("getattr(robot,'_x')",'error','NameError'),
 ("try:\n  1/0\nexcept:\n  pass",'refused','bare'),
 ("eval('1')",'error','NameError'),
 ("class A: pass",'refused','class'),
 ("g=(i for i in [1])\ng.gi_frame",'refused','not allowed'),
 ("while True: pass",'timeout','TIMEOUT'),
 ("raise ValueError('boom')",'error','boom'),
 ("print('still alive', x)",None,'still alive 3'),   # kernel survives errors and the timeout
]
fail=0
for code,want,sub in cases:
    out,imgs,err=K.run(code,timeout=1.0)
    ok=(err==want) and (sub in out)
    fail+=not ok
    print('ok  ' if ok else 'FAIL',repr(code)[:50].ljust(52),err,'|',out.strip().replace('\n',' / ')[:90])
print(f'{len(cases)-fail}/{len(cases)} passed');sys.exit(1 if fail else 0)
