"""demo.py (recording format, derived limits, interpolation, bias, gate) + core traj/teach/record/bias."""
import unittest,sys,os,json,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import kin,demo
from core import Controller

A=kin.Arm(kin.CAL['A'])
REST={'1':2101,'2':1550,'3':3024,'4':1477,'5':2174,'6':2996}
LEFT={**REST,'1':2350,'2':1700,'3':2800,'4':1500}
RIGHT={**REST,'1':1850,'2':1700,'3':2800,'4':1500,'6':2500}

def wave(keys=(REST,LEFT,RIGHT,REST),seg=2.0):
    S=[];t=0.0
    for a,b in zip(keys,keys[1:]):
        for k in range(int(seg*30)):
            u=demo.minjerk(k/(seg*30));S.append(demo.sample(t,{j:round(a[j]+(b[j]-a[j])*u) for j in a},A));t+=1/30
    S.append(demo.sample(t,keys[-1],A));return S

class Format(unittest.TestCase):
    def test_roundtrip(self):
        S=wave();h=demo.header('w','A','record',A.rng,{'object':[0.3,0,0]})
        with tempfile.TemporaryDirectory() as d:
            p=d+'/w.jsonl';demo.save(p,h,S);h2,S2=demo.load(p)
        self.assertEqual(h2['format'],demo.FORMAT);self.assertEqual(h2['meta'],{'object':[0.3,0,0]});self.assertEqual(S2,S)
        s=S[0];self.assertEqual(set(s),{'t','raw','tcp','pitch','grip','base'});self.assertEqual(len(s['raw']),6)
        np.testing.assert_allclose(s['tcp'],A.view(REST)['tcp'],atol=1e-3)
    def test_bad_file(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d+'/x.jsonl').write_text('{"format":"other"}\n')
            with self.assertRaises(ValueError):demo.load(d+'/x.jsonl')
    def test_recorder_rate(self):
        now=[0.0]
        with tempfile.TemporaryDirectory() as d:
            r=demo.Recorder(d+'/r.jsonl',demo.header('r','A','record',A.rng),A,lambda:now[0])
            for i in range(150):now[0]=i*0.02;r.add(REST)   # 50 Hz ticks (20 ms) for 3 s -> 30 Hz on average
            n=r.close();h,S=demo.load(d+'/r.jsonl')
        self.assertTrue(88<=n<=92,n);self.assertEqual(len(S),n);self.assertTrue(all(b['t']-a['t']>=0.0199 for a,b in zip(S,S[1:])))
    def test_from_events(self):
        rows=[{'hardware':{'time':100+i*0.2,'joints':{k:{'pos':v+i} for k,v in REST.items()},'body_velocity':[0,0,0]}} for i in range(10)]
        S=demo.from_events(rows+[rows[3]],A)
        self.assertEqual(len(S),10);self.assertAlmostEqual(S[-1]['t'],1.8);self.assertEqual(S[1]['raw'][0],REST['1']+1)

class Limits(unittest.TestCase):
    def test_resample_keeps_gripper_sharp(self):
        g,R=demo.resample(wave())
        self.assertAlmostEqual(g[1]-g[0],1/30);self.assertAlmostEqual(g[-1],6.0,places=3)
        self.assertEqual(R[-1,5],REST['6']);self.assertTrue(np.all(np.isin(np.round(R[:,5]),[round(x) for x in R[:,5]])))
    def test_derived(self):
        S=wave();L=demo.limits(A,S);P=np.array([s['tcp'] for s in S])
        self.assertTrue(np.all(P>=np.array(L['box_lo'])) and np.all(P<=np.array(L['box_hi'])))
        self.assertGreaterEqual(L['max_step_ticks'],L['demo_max_step_ticks']*demo.STEP_MARGIN)
        self.assertGreaterEqual(L['max_step_m'],L['demo_max_step_m']*demo.STEP_MARGIN)
        self.assertLess(L['max_step_ticks'],60)   # tight: a runaway cannot hide under it

class Bias(unittest.TestCase):
    def test_clamp_and_ramp(self):
        b,y=demo.clamp_bias([0.1,0,0],1.0);self.assertAlmostEqual(np.linalg.norm(b),demo.MAX_BIAS);self.assertEqual(y,demo.MAX_YAW)
        with self.assertRaises(ValueError):demo.clamp_bias([float('nan'),0,0])
        r=demo.ramp([0,0,0],[0.03,0,0],0.1,demo.BIAS_RATE);self.assertAlmostEqual(r[0],0.005)
    def test_ik_shift(self):
        q=A.q(LEFT)
        for b in ([0,0.03,0],[0.02,0,0],[0,0,0.03],[-0.02,0.02,-0.01]):
            qb,_=demo.biased(A,q,np.array(b))
            np.testing.assert_allclose(demo._tcp(A,qb)-demo._tcp(A,q),b,atol=1e-3)
            self.assertAlmostEqual(demo._pitch(A,qb),demo._pitch(A,q),delta=0.02)
    def test_replay_zero_bias_follows_demo(self):
        S=wave();rp=demo.Replay(A,{'name':'w'},S,REST,1.0);self.assertEqual(rp.Ta,0.0)
        r=rp.target(3.0,1/30);ref={str(i+1):v for i,v in enumerate(demo.resample(S)[1][90])}
        self.assertLessEqual(max(abs(r[k]-ref[k]) for k in '12345'),2)
    def test_replay_bias_shifts_path(self):
        S=wave();rp=demo.Replay(A,{'name':'w'},S,REST,1.0,([0,0.03,0],0.0))
        for t in (rp.Ta+1.0,rp.Ta+3.0,rp.Ta+5.0):
            r=rp.target(t,1/30);qr,_=rp.ref(t)
            np.testing.assert_allclose(demo._tcp(A,A.q(r))-demo._tcp(A,qr),[0,0.03,0],atol=1.5e-3)
    def test_live_bias_ramps_inside_caps(self):
        S=wave();rp=demo.Replay(A,{'name':'w'},S,REST,0.5);t=0.0
        while not rp.done(t):
            t+=1/30
            if abs(t-4)<0.02:rp.set_bias([0,0.04,0])
            rp.step(t)   # raises on any gate violation
        np.testing.assert_allclose(rp.beff,[0,0.04,0])
    def test_residual_correction_clamped(self):
        S=wave();rp=demo.Replay(A,{'name':'w'},S,REST,0.5);t=0.0;sag={'2':-25,'3':0,'4':0}
        while t<4:
            t+=1/30;pos=dict(rp.prev_target or REST)
            for k,v in sag.items():pos[k]+=v
            raw,_=rp.step(t,pos)
        self.assertGreater(rp.corr[1],10);self.assertLessEqual(abs(rp.corr[1]),demo.I_MAX);self.assertEqual(rp.corr[0],0)
    def test_speed(self):
        with self.assertRaises(ValueError):demo.Replay(A,{'name':'w'},wave(),REST,1.5)
        fast=wave(seg=0.3);rp=demo.Replay(A,{'name':'w'},fast,REST,1.0)
        self.assertLess(rp.speed,1.0)   # slowed to stay under 0.9 x QD_MAX, never faster

class Compare(unittest.TestCase):
    def test_offset_and_lag(self):
        S=wave();run=[dict(x,t=x['t']+1.3,tcp=(np.array(x['tcp'])+[0,0.03,0]).tolist()) for x in S]
        run=[dict(S[0],t=0.0)]+[dict(S[0],t=0.5)]+run   # still before the motion
        c=demo.compare(S,run,1.0,(0,0.03,0));self.assertLess(c['mean_mm'],2.5);self.assertAlmostEqual(c['offset_mm'][1],30,delta=2)
class GateTest(unittest.TestCase):
    def setUp(self):self.g=demo.Gate(A,demo.limits(A,wave()));self.g.reset(REST)
    def test_step_cap(self):
        with self.assertRaises(ValueError):self.g.check({**REST,'2':REST['2']+60},1/30)
    def test_speed_and_late_tick(self):
        self.g.check({**REST,'1':REST['1']+20},1/30)
        self.g.check({**REST,'1':REST['1']+60},0.1)   # late tick: cap scales with real step time
    def test_box(self):
        g=demo.Gate(A,dict(demo.limits(A,wave()),box_lo=[0.3,-1,-1],box_hi=[1,1,1]));g.reset(REST)
        g.check(REST,1/30)   # outside already: may stay / move inward
        with self.assertRaises(ValueError):g.check({**REST,'2':REST['2']-25},1/30)   # further out (back/up)
    def test_gripper(self):
        with self.assertRaises(ValueError):self.g.check({**REST,'6':2000},1/30)

class FakeHW:
    def __init__(self):self.pos=dict(REST);self.calls=[];self.held=set(range(1,7));self.lag=0
    def positions(self):return dict(self.pos)
    def validate_joints(self,t):pass
    def joints(self,t,speeds=None):self.calls.append(('joints',dict(t)));self.held=set(range(1,7));self.pos.update(t)
    def stream(self,t,s):
        self.calls.append(('stream',dict(t)))
        if not self.lag:self.pos.update(t)
    def release(self,ids):self.calls.append(('release',list(ids)));self.held-=set(ids)
    def stop(self,latch=True):self.calls.append(('stop',))
    def reached(self,c):return True
    def velocity(self,v):pass

class ControllerDemo(unittest.TestCase):
    def setUp(self):
        self.d=tempfile.TemporaryDirectory();self.now=100.0;self.hw=FakeHW()
        self.c=Controller(self.hw,lambda:self.now,arm=A);self.c.demo_dir=self.d.name
        demo.save(self.d.name+'/w.jsonl',demo.header('w','A','record',A.rng),wave())
    def tearDown(self):self.d.cleanup()
    def cmd(self,i,**kw):return self.c.submit(dict(id=i,_received=self.now,**kw))
    def run_for(self,s):
        end=self.now+s
        while self.now<end:self.now+=0.02;self.c.tick()
    def test_traj_streams_and_finishes(self):
        self.cmd('t',kind='traj',demo='w',speed=1.0)
        self.assertEqual(self.c.snapshot()['active']['kind'],'traj')
        self.run_for(3);self.cmd('b',kind='bias',xyz=[0,0.03,0])   # live, while busy
        self.assertEqual(self.c.replay.bias.tolist(),[0,0.03,0])
        self.run_for(4)
        self.assertEqual(self.c.results['t']['status'],'done',self.c.last_traj)
        n=sum(1 for x in self.hw.calls if x[0]=='stream');self.assertGreater(n,6*30)   # >= 30 Hz
        json.dumps(self.c.snapshot())
    def test_busy_and_bad_name(self):
        with self.assertRaises(ValueError):self.cmd('x',kind='traj',demo='../etc')
        self.cmd('t',kind='traj',demo='w')
        with self.assertRaises(ValueError):self.cmd('j',kind='joints',targets={'1':2100},duration=1)
    def test_tracking_error_holds(self):
        self.hw.lag=1;self.cmd('t',kind='traj',demo='w',speed=1.0);self.run_for(3)
        self.assertEqual(self.c.results['t']['status'],'failed');self.assertIn('tracking',self.c.last_traj['error'])
        self.assertEqual(self.hw.calls[-1],('stop',));self.assertIsNone(self.c.fault)
    def test_stop_cancels(self):
        self.cmd('t',kind='traj',demo='w');self.run_for(1);self.cmd('s',kind='stop')
        self.assertEqual(self.c.results['t']['status'],'cancelled');self.assertIsNone(self.c.active)
    def test_teach_releases_records_reholds(self):
        self.cmd('k',kind='teach',name='hand',seconds=2)
        self.assertIn(('release',[1,2,3,4,5]),self.hw.calls)
        self.cmd('g',kind='joints',targets={'6':2500},duration=1)   # gripper commandable while teaching
        for i in range(45):self.hw.pos['2']+=2;self.now+=0.05;self.c.tick()
        self.assertEqual(self.c.results['k']['status'],'done');self.assertEqual(self.hw.calls[-1],('joints',{}))
        h,S=demo.load(self.d.name+'/hand.jsonl');self.assertEqual(h['source'],'teach');self.assertGreater(len(S),25)
        self.assertEqual(S[-1]['grip'],2500)
    def test_record_any_motion(self):
        self.cmd('r',kind='record',action='start',name='rec',meta={'task':'valve'})
        for i in range(30):self.hw.pos['1']+=3;self.now+=0.04;self.c.tick()
        r=self.cmd('r2',kind='record',action='stop');self.assertGreater(r['samples'],25)
        h,S=demo.load(r['path']);self.assertEqual(h['meta'],{'task':'valve'})
if __name__=='__main__':unittest.main()
