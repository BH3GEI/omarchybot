"""Robot-time accounting (twin-pipe). The twin's sim_s counts physics only: while the harness computes (imagination, IK
screening, perception, LLM), the twin's clock stands still, but a real robot would stand still in real time. This module
splits the episode's wall clock into exclusive sections so the episode can report the equivalent real-robot duration:

    eq_s = sim_s + stall_s,   stall_s = wall time the robot waited for computation,   move_frac = sim_s / eq_s

Sections (exclusive: time goes to the innermost open section; inside a STICKY section nested sections are ignored, e.g.
particle_view's SimEnv ticks inside 'imagine' stay imagination):
  phys    the twin's physics + controller ticks (and the suite's monitors)  -> robot time, already in sim_s
  render  the twin's camera rendering (+ suite camera noise)                -> sensor emulation, not robot time
  imagine, screen, critic, llm, percep, other                               -> computation: the robot waits
'other' is everything outside a named section (IK solves inside skills, registration, python glue).
Reading wall clocks never changes what the harness does."""
import time
from collections import defaultdict
from contextlib import contextmanager

T=defaultdict(float)
NOT_STALL=('phys','render')
STICKY={'imagine','screen','critic','llm'}
_stack=[];_t=[time.perf_counter()]

def _switch():
    now=time.perf_counter();T[_stack[-1] if _stack else 'other']+=now-_t[0];_t[0]=now

@contextmanager
def sec(k):
    if _stack and _stack[-1] in STICKY:   # nested in a computation that is accounted as a whole
        yield;return
    _switch();_stack.append(k)
    try:yield
    finally:_switch();_stack.pop()

def snap():
    _switch();return dict(T)

def delta(a,b):
    """per-section seconds between two snaps"""
    return {k:round(b.get(k,0.0)-a.get(k,0.0),2) for k in sorted(set(a)|set(b)) if b.get(k,0.0)-a.get(k,0.0)>0.005}

def summary(d,sim_s,hidden=0.0):
    """d: delta() of an episode; hidden: computation overlapped with robot motion (DORA_PIPE), not a stall"""
    comp=sum(v for k,v in d.items() if k not in NOT_STALL)
    stall=max(0.0,comp-hidden);eq=sim_s+stall
    return {'stall_s':round(stall,1),'eq_s':round(eq,1),'move_frac':round(sim_s/eq,3) if eq>0 else None}

MARKS=[];ON=[False]   # on only in the episode's own process (world-model rollouts run the same skills elsewhere)
def mark(name,env):
    """timeline point: (name, sim clock, computation so far in s); read by the episode record only"""
    if not ON[0]:return
    d=snap();MARKS.append((name,round(float(env.clock()),2),round(sum(v for k,v in d.items() if k not in NOT_STALL),2)))
def marks_rel(sim0,comp0):
    return [[n,round(t-sim0,2),round(c-comp0,2)] for n,t,c in MARKS]
def comp(d):return sum(v for k,v in d.items() if k not in NOT_STALL)
