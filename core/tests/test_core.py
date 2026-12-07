import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import Controller
class Fake:
 def __init__(self):self.calls=[];self.ok=True
 def validate_joints(self,t):
  if any(abs(v)>400 for v in t.values()):raise ValueError('step')
 def velocity(self,v):self.calls.append(('velocity',v))
 def joints(self,t):self.calls.append(('joints',t))
 def stop(self,latch=True):self.calls.append(('stop',) if latch else ('stop-nolatch',))
 def reached(self,c):return self.ok
class Tests(unittest.TestCase):
 def setUp(self):self.now=10;self.h=Fake();self.c=Controller(self.h,lambda:self.now)
 def command(self,**kw):return dict(id='a',kind='velocity',velocity=[.02,0,0],duration=.5,_received=self.now,**kw)
 def test_deadline(self):
  self.c.submit(self.command());self.now+=.51;self.c.tick();self.assertEqual(self.c.results['a']['status'],'done');self.assertEqual(self.h.calls[-1],('stop-nolatch',))
 def test_duplicate_no_replay(self):
  x=self.command();self.c.submit(x);self.c.submit(x);self.assertEqual(len(self.h.calls),1)
 def test_stale(self):
  x=self.command();self.now+=1
  with self.assertRaises(ValueError):self.c.submit(x)
  self.assertFalse(self.h.calls)
 def test_limits(self):
  for v in [[float('nan'),0,0],[.1,.1,0],[0,0,.31],[True,0,0]]:
   x=self.command();x['velocity']=v
   with self.assertRaises(ValueError):self.c.submit(x)
 def test_busy(self):
  self.c.submit(self.command());x=self.command();x['id']='b'
  with self.assertRaises(ValueError):self.c.submit(x)
 def test_stop(self):
  self.c.submit(self.command());self.c.submit({'id':'s','kind':'stop'});self.assertEqual(self.c.results['a']['status'],'cancelled')
 def test_joint_failure(self):
  self.h.ok=False;self.c.submit(dict(id='j',kind='joints',targets={'5':20},duration=.5,_received=self.now));self.now+=1;self.c.tick();self.assertEqual(self.c.results['j']['status'],'failed')
 def test_start_failure_stops(self):
  def fail(v):raise RuntimeError('bus')
  self.h.velocity=fail
  with self.assertRaises(RuntimeError):self.c.submit(self.command())
  self.assertEqual(self.h.calls[-1],('stop',));self.assertEqual(self.c.results['a']['status'],'failed')
if __name__=='__main__':unittest.main()
