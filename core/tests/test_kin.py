import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import kin
from core import Controller
REST_A={'1':2100,'2':1450,'3':3064,'4':1426,'5':2174,'6':2996}   # A folded rest, probed read-only
class Kin(unittest.TestCase):
 def setUp(self):self.a=kin.Arm(kin.CAL['A'])
 def test_raw_rad(self):
  q=self.a.q(REST_A);np.testing.assert_allclose(q,[-0.014,-1.048,1.68,-0.746,0.123],atol=2e-3)
  self.assertAlmostEqual(self.a.grip(REST_A),1.341,places=2)
  self.assertEqual(self.a.raw(q),{k:v for k,v in REST_A.items() if k!='6'})
 def test_fk_zero_and_rest(self):
  np.testing.assert_allclose(kin.CHAIN.forward(np.zeros(5))[0],[0.391,0,0.226],atol=2e-3)
  v=self.a.view(REST_A);self.assertTrue(0.10<v['tcp'][2]<0.16 and v['reach']<kin.R_EXT)
 def test_ik_roundtrip(self):
  for x,p in [((0.25,0,0.10),None),((0.28,0.05,0.08),None),((0.25,0,0.05),0.6),((0.35,0,0.2),0.0)]:
   new={**REST_A,**self.a.ik(x,REST_A,p)};v=self.a.view(new)
   np.testing.assert_allclose(v['tcp'],x,atol=6e-3)
   if p is not None:self.assertAlmostEqual(v['pitch'],p,delta=0.04)
   self.assertEqual(new['5'],REST_A['5'])
 def test_ik_unreachable(self):
  with self.assertRaises(ValueError):self.a.ik((0.54,0,0.1),REST_A)
 def test_check(self):
  sp=self.a.check(REST_A,{'4':1700},1.4);self.assertTrue(all(1<=s<=1/kin.TICK for s in sp.values()))
  for tg,t,msg in [({'4':1900},3,'step'),({'4':1700},1.0,'too fast'),({'2':3500},3,'limit')]:
   with self.assertRaisesRegex(ValueError,msg):self.a.check(REST_A,tg,t)
 def test_floor(self):
  low={**REST_A,**self.a.raw(np.array([0,0.4,0,0.5,0]))}   # tcp z 0.032, reaching forward
  self.assertGreater(self.a.view(low)['tcp'][2],kin.Z_MIN)
  with self.assertRaisesRegex(ValueError,'keep-out'):self.a.check(low,{'4':low['4']+300},3)
  self.a.check(low,{'4':low['4']-300},3)   # lifting away is fine
 def test_out_of_limit_may_only_move_in(self):
  out={**REST_A,'3':3110}   # elbow just past the URDF limit (as seen on B)
  self.a.check(out,{'3':3000},3)
  with self.assertRaisesRegex(ValueError,'limit'):self.a.check(out,{'3':3150},3)
 def test_speed_profile(self):
  self.assertIsNone(kin.speed_for(400,0.5,1.0));v=kin.speed_for(400,2,1.0)
  self.assertTrue(400/v+v/kin.ACC<=1.6+1e-6)
  self.assertLessEqual(kin.speed_for(400,kin.min_duration(400,1.0)+1e-6,1.0),1/kin.TICK+1)

REST_B={'1':2077,'2':1411,'3':3064,'4':1666,'5':1861,'6':2092}   # B folded rest (2026-10-29)
class FloorB(unittest.TestCase):
 """B: measured floor 0.177 m below the mount (calib/B.json), deck protected behind DECK_X, joint-zero DELTA."""
 def setUp(self):self.a=kin.Arm(kin.CAL['B'])
 def floor_z(self,x,y):n,h=self.a.floor;return -(h+n[0]*x+n[1]*y)/n[2]
 def test_identity(self):
  self.assertEqual(kin.bot_for(kin.CAL['B']),'B');self.assertEqual(kin.bot_for(kin.CAL['A']),'A')
  self.assertIsNone(kin.bot_for({**kin.CAL['B'],2:(800,3388)}));self.assertIsNone(kin.Arm({**kin.CAL['B'],2:(800,3388)}).floor)
  self.assertLess(self.floor_z(0.25,0),-0.15)
 def test_delta_geometry_only(self):
  q=self.a.q(REST_B);self.assertEqual(self.a.raw(q),{k:v for k,v in REST_B.items() if k!='6'})   # command mapping unchanged
  np.testing.assert_allclose(self.a.fk(REST_B)[0],kin.CHAIN.forward(q+np.array(kin.DELTA['B']))[0])
  tg,_,_=self.a.retract(REST_B) if self.a.reach(q)>0 else (None,0,0);self.assertTrue(tg)   # REST stays EEPROM-based
 def test_reach_below_deck_to_floor(self):
  for x,p in [((0.22,0,-0.09),None),((0.25,0.04,-0.12),1.3),((0.2,-0.05,-0.13),None)]:
   new={**REST_B,**self.a.ik(x,REST_B,p)};np.testing.assert_allclose(self.a.view(new)['tcp'],x,atol=6e-3)
   self.assertGreater(self.a.clearance(self.a.q(new)),0)
 def test_floor_keepout(self):
  zf=self.floor_z(0.25,0)
  self.a.ik((0.25,0,zf+kin.FLOOR_CLEAR+0.01),REST_B,1.3)
  with self.assertRaisesRegex(ValueError,'keep-out'):self.a.ik((0.25,0,zf+0.01),REST_B,1.3)
  with self.assertRaisesRegex(ValueError,'keep-out'):self.a.ik((0.25,0,zf-0.05),REST_B)
 def test_deck_keepout(self):
  with self.assertRaisesRegex(ValueError,'keep-out'):self.a.ik((0.10,0.18,0.0),REST_B)   # over the deck, below its surface
  self.a.ik((0.10,0.18,0.05),REST_B)
 def test_check_descent_into_floor(self):
  near={**REST_B,**self.a.ik((0.25,0,self.floor_z(0.25,0)+0.035),REST_B,1.3)}
  self.assertGreater(self.a.clearance(self.a.q(near)),0)
  with self.assertRaisesRegex(ValueError,'keep-out'):self.a.check(near,{'2':near['2']+120},3)   # lift joint down -> floor
  self.a.check(near,{'2':near['2']-120},3)   # back up is fine
 def test_links_sampled(self):
  P=self.a.samples(self.a.q(REST_B));self.assertGreater(len(P),20)
  np.testing.assert_allclose(P[-1],self.a.points(self.a.q(REST_B))[2])

class Hw:
 def __init__(self,pos):self.pos=dict(pos);self.calls=[];self.held={1}
 def positions(self):return dict(self.pos)
 def validate_joints(self,t):pass
 def joints(self,t,speeds=None):self.calls.append(('joints',dict(t),speeds));self.pos.update({str(k):v for k,v in t.items()})
 def stop(self,latch=True):self.calls.append(('stop',) if latch else ('stop-nolatch',))
 def reached(self,c):return True
EXT={**REST_A,**kin.Arm(kin.CAL['A']).raw(np.array([0,0.2,0,0.3,0.123]))}   # reaching forward: tcp (0.39,0,0.12), reach 0.21
class Controlled(unittest.TestCase):
 def setUp(self):self.now=10;self.a=kin.Arm(kin.CAL['A'])
 def ctl(self,pos):self.h=Hw(pos);self.c=Controller(self.h,lambda:self.now,arm=self.a);return self.c
 def run_for(self,s):
  end=self.now+s
  while self.now<end:self.now+=0.1;self.c.tick()
 def test_pose(self):
  c=self.ctl(REST_A);c.submit(dict(id='p',kind='pose',xyz=[0.27,0,0.13],duration=2,_received=self.now))
  _,t,sp=self.h.calls[-1];self.assertEqual(set(sp),set(t)&set('12345'));self.assertTrue(set(t)<=set('1234'))
  np.testing.assert_allclose(self.a.view(self.h.pos)['tcp'],[0.27,0,0.13],atol=6e-3)
  self.run_for(2.1);self.assertEqual(c.results['p']['status'],'done')
 def test_pose_rejects(self):
  c=self.ctl(REST_A)
  for kw,msg in [(dict(xyz=[0.54,0,0.1]),'no IK'),(dict(xyz=[0.9,0,0.1]),'keep-out'),(dict(xyz=[0.25,0,0.0]),'keep-out'),(dict(xyz=[0.25,0,'x']),'invalid xyz'),(dict(xyz=[0.27,0,0.13],duration=0.3),'too fast')]:
   with self.assertRaisesRegex(ValueError,msg):c.submit(dict(dict(id=str(kw),kind='pose',duration=2,_received=self.now),**kw))
  self.assertFalse(self.h.calls)
 def test_joints_gated(self):
  c=self.ctl(REST_A)
  with self.assertRaisesRegex(ValueError,'step'):c.submit(dict(id='j',kind='joints',targets={'4':1900},duration=3,_received=self.now))
  c.submit(dict(id='g',kind='joints',targets={'6':2700},duration=1,_received=self.now));self.assertEqual(self.h.calls[-1],('joints',{'6':2700},{}))
 def test_retract_after_hold(self):
  c=self.ctl(EXT);self.run_for(kin.HOLD_S-1);self.assertFalse(self.h.calls)
  self.run_for(1.6);self.assertEqual(c.active['kind'],'retract');self.assertLess(self.a.reach(self.a.q(self.h.pos)),kin.R_EXT)
  self.assertEqual(self.h.pos['6'],EXT['6']);self.assertEqual(self.h.pos['1'],EXT['1'])
  self.run_for(10);self.assertEqual(c.results['retract-1']['status'],'done');self.assertIsNone(c.active);self.assertEqual(c.retracts,1)
 def test_new_command_resets_hold(self):
  c=self.ctl(EXT);self.run_for(kin.HOLD_S-2)
  c.submit(dict(id='w',kind='joints',targets={'5':EXT['5']+50},duration=1,_received=self.now));self.run_for(kin.HOLD_S-2)
  self.assertEqual(c.retracts,0);self.run_for(3);self.assertEqual(c.retracts,1)
 def test_total_cap(self):
  c=self.ctl(EXT);n=0
  while self.now<10+kin.EXT_MAX_S-1:
   n+=1;c.submit(dict(id='w%d'%n,kind='joints',targets={'5':EXT['5']+n%2*50},duration=1,_received=self.now));self.run_for(2)
  self.assertEqual(c.retracts,0);self.run_for(3);self.assertEqual(c.retracts,1)
 def test_stop_cancels_no_retry(self):
  c=self.ctl(EXT);self.h.joints=lambda t,s=None:self.h.calls.append(('joints',t,s))   # arm does not move
  self.run_for(kin.HOLD_S+1);c.submit({'id':'s','kind':'stop'});self.run_for(5)
  self.assertEqual(c.retracts,1);self.assertIn('no retry',c.snapshot()['posture'])
 def test_not_held_never_moves(self):
  c=self.ctl(EXT);self.h.held=set();self.run_for(kin.EXT_MAX_S+2);self.assertFalse(self.h.calls)
class Latch(Controlled):
 def test_deadline_keeps_goal_cancel_latches(self):
  c=self.ctl(REST_A);c.submit(dict(id='a',kind='joints',targets={'6':2700},duration=1,_received=self.now));self.run_for(1.2)
  self.assertEqual(self.h.calls[-1],('stop-nolatch',))   # reached deadline: no re-latch (no gravity-sag ratchet)
  c.submit(dict(id='b',kind='joints',targets={'6':2600},duration=1,_received=self.now));c.submit({'id':'s','kind':'stop'})
  self.assertEqual(self.h.calls[-1],('stop',))           # explicit stop freezes the arm where it is

class Lease(Controlled):
 def lease(self,c,s,i='L'):return c.submit({'id':i,'kind':'lease','seconds':s})
 def flow(self,c,until,n0=0):
  n=n0
  while self.now<until and not c.retracts:
   n+=1;c.submit(dict(id='f%d'%n,kind='joints',targets={'5':EXT['5']+n%2*50},duration=1,_received=self.now));self.run_for(2)
  return n
 def test_lease_extends_total_cap(self):
  c=self.ctl(EXT);self.assertEqual(self.lease(c,60)['status'],'done')
  n=self.flow(c,10+55);self.assertEqual(c.retracts,0)   # commanded for 55 s > EXT_MAX_S
  self.flow(c,10+70,n);self.assertEqual(c.retracts,1)  # lease over -> retract
 def test_lease_keeps_hold_rule(self):
  c=self.ctl(EXT);self.lease(c,60);self.run_for(kin.HOLD_S+1);self.assertEqual(c.retracts,1)
 def test_lease_bounded_per_extension(self):
  c=self.ctl(EXT);n=self.flow(c,10+20);self.assertEqual(c.retracts,0)
  self.lease(c,90,'L2');self.assertLessEqual(c.lease_until,c.ext_since+kin.LEASE_MAX+1e-9)   # counted from extension start
  self.assertLess(c.lease_until-self.now,kin.LEASE_MAX-15)
  self.flow(c,10+kin.LEASE_MAX+3,n);self.assertEqual(c.retracts,1)
 def test_lease_invalid_and_stop(self):
  c=self.ctl(EXT)
  for s in (0,-1,kin.LEASE_MAX+1,'x',float('nan')):
   with self.assertRaisesRegex(ValueError,'lease'):self.lease(c,s,'bad%r'%(s,))
  self.lease(c,60);c.submit({'id':'s','kind':'stop'});self.assertEqual(c.snapshot()['lease_s'],0)
  self.flow(c,10+kin.EXT_MAX_S+3);self.assertEqual(c.retracts,1)

if __name__=='__main__':unittest.main()
