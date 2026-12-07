"""hub-control pure logic: supervisor (watchdog, e-stop), MCP tools -> controller loop, e-stop latch + evdev parsing.
No dora, no robot: core.Controller + kin.Arm (unchanged) drive a FakeHardware on a simulated clock."""
import unittest,sys,os,json,struct,threading,queue,tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE));sys.path.insert(1,str(HERE.parents[1]))
import numpy as np
import kin
from core import Controller
from supervisor import Supervisor
from fakehw import FakeHardware
from tools import Tools,text
import estop

class Clock:
    def __init__(self):self.t=100.0
    def __call__(self):return self.t

class Rig:
    """tools -> supervisor -> controller -> fake hw, stepped at 50 ms like the dataflow timers."""
    def __init__(self,bot='A',pos=None):
        self.clk=Clock();self.hw=FakeHardware(bot,self.clk,pos);self.arm=kin.Arm(self.hw.ranges())
        self.c=Controller(self.hw,self.clk,arm=self.arm);self.sup=Supervisor(self.c,self.clk)
        self.replies={};self.sent=[]
        self.tools=Tools(self.send,lambda cid,r:self.replies.__setitem__(cid,r),self.clk,bot=bot)
        self.publish()
    def send(self,cmd):
        self.sent.append(cmd)
        try:self.sup.submit(cmd,'tools')
        except Exception:pass
    def publish(self):
        st=self.hw.state()
        self.tools.on_state({'ready':True,'bot':self.hw.bot,**self.sup.snapshot(),'hardware':st,'ranges':self.hw.ranges(),
                             'arm':self.arm.view({k:v['pos'] for k,v in st['joints'].items()})})
    def run(self,s,alive=True):
        for _ in range(int(round(s/0.05))):
            self.clk.t+=0.05
            if alive:self.sup.heard('tools',alive=True)
            self.sup.tick();self.publish();self.tools.on_tick()
    def call(self,name,wait=8,**args):
        cid='c%d'%len(self.replies)+name;self.tools.on_call(cid,{'name':name,'arguments':args})
        t=0
        while cid not in self.replies and t<wait:self.run(0.05);t+=0.05
        r=self.replies.get(cid)
        if r is None:return None
        try:return r,json.loads(r['content'][0]['text'])
        except ValueError:return r,r['content'][0]['text']

class ToolsTest(unittest.TestCase):
    def test_read_only(self):
        g=Rig();r,v=g.call('state');self.assertFalse(r['isError']);self.assertIn('tcp',v);self.assertFalse(v['estop']['latched'])
        r,v=g.call('fk');np.testing.assert_allclose(v['tcp'],kin.Arm(kin.CAL['A']).view(g.hw.positions())['tcp'],atol=1e-3)
        self.assertFalse(g.sent)   # read-only tools never command
    def test_goto_reaches_target_through_pose_commands(self):
        g=Rig();r,v=g.call('goto',x=0.27,y=0.0,z=0.13)
        self.assertTrue(v['done'],v);self.assertTrue(all(c['kind']=='pose' for c in g.sent))
        np.testing.assert_allclose(g.arm.view(g.hw.positions())['tcp'],[0.27,0,0.13],atol=8e-3)
    def test_goto_keepout_rejected_by_planner_or_controller(self):
        g=Rig();r,v=g.call('goto',x=0.25,y=0,z=0.0)
        self.assertTrue(r['isError']);self.assertIn('keep-out',r['content'][0]['text']);self.assertFalse(g.hw.log)
    def test_joints_over_step_rejected_by_controller(self):
        g=Rig();r,v=g.call('joints',delta={'4':500},duration=3)
        self.assertEqual(v['status'],'rejected');self.assertIn('step',v['error']);self.assertFalse(g.hw.log)
    def test_velocity_limit_and_deadline(self):
        g=Rig();r,v=g.call('base_velocity',vx=0.5,duration=1);self.assertEqual(v['status'],'rejected');self.assertIn('velocity limit',v['error'])
        r,v=g.call('base_velocity',vx=0.05,duration=0.5);self.assertEqual(v['status'],'done')
        self.assertEqual(g.hw.wheel,{7:0,8:0,9:0});self.assertEqual(g.hw.log[-1],('stop',))
    def test_gripper_close_steps_until_done(self):
        g=Rig();r,v=g.call('gripper',action='close');st=[s['status'] for s in v['steps']]
        # nothing in the jaws: closes 350/step until the servo range (EEPROM min 2037) makes the controller refuse
        self.assertEqual(st[:2],['done','done']);self.assertEqual(st[-1],'rejected');self.assertIn('limit',v['steps'][-1]['error'])
        self.assertGreaterEqual(g.hw.positions()['6'],kin.CAL['A'][6][0])
    def test_stop_preempts_running_job(self):
        g=Rig();g.tools.on_call('m',{'name':'base_velocity','arguments':{'vx':.05,'duration':3}});g.run(0.3)
        self.assertEqual(g.hw.wheel!={7:0,8:0,9:0},True)
        r,v=g.call('stop');self.assertEqual(v['cancelled_jobs'],1);self.assertTrue(g.replies['m']['isError'])
        self.assertEqual(g.hw.wheel,{7:0,8:0,9:0})
    def test_unknown_tool_and_bad_args(self):
        g=Rig();r,_=g.call('fly');self.assertTrue(r['isError'])
        r,_=g.call('goto',x=1);self.assertTrue(r['isError'])
    def test_stale_state_refused(self):
        g=Rig();g.clk.t+=5;r,_=g.call('joints',wait=0,delta={'5':10});self.assertTrue(r['isError']);self.assertIn('stale',r['content'][0]['text'])
    def test_camera_snapshot(self):
        import io
        from PIL import Image,ImageDraw
        g=Rig();im=Image.new('RGB',(640,480),(120,118,110));ImageDraw.Draw(im).ellipse([300,300,340,336],fill=(120,40,200))
        b=io.BytesIO();im.save(b,'JPEG');g.tools.on_image(b.getvalue())
        with tempfile.TemporaryDirectory() as d:
            import tools;tools.SNAP_DIR=Path(d)
            r=g.replies;g.tools.on_call('cam',{'name':'camera_snapshot','arguments':{}})
            res=r['cam'];info=json.loads(res['content'][0]['text'])
            self.assertTrue(Path(info['path']).exists());self.assertEqual(res['content'][1]['type'],'image')
            self.assertLess(abs(info['purple_blob']['center_px'][0]-320),4)

class SupervisorTest(unittest.TestCase):
    def test_watchdog_stops_when_source_silent(self):
        g=Rig();g.tools.on_call('m',{'name':'base_velocity','arguments':{'vx':.05,'duration':3}});g.run(0.2)
        self.assertIsNotNone(g.c.active);g.run(0.7,alive=False)
        self.assertIsNone(g.c.active);self.assertEqual(g.hw.wheel,{7:0,8:0,9:0})
        self.assertIn('watchdog',g.replies['m']['content'][0]['text'])
    def test_no_heartbeat_source_only_watched_for_close(self):
        g=Rig();g.sup.submit({'id':'g1','kind':'velocity','velocity':[.05,0,0],'duration':2,'_received':g.clk()},'gateway')
        for _ in range(20):g.clk.t+=0.05;g.sup.tick()
        self.assertIsNotNone(g.c.active)          # 1 s without gateway traffic: still driving (bounded by duration)
        g.sup.source_closed('gateway');self.assertIsNone(g.c.active)
    def test_watchdog_on_input_closed(self):
        g=Rig();g.tools.on_call('m',{'name':'base_velocity','arguments':{'vx':.05,'duration':3}});g.run(0.1)
        g.sup.source_closed('tools');self.assertIsNone(g.c.active);self.assertEqual(g.hw.log[-1],('stop',))
    def test_estop_latch_blocks_and_release(self):
        g=Rig();g.tools.on_call('m',{'name':'base_velocity','arguments':{'vx':.05,'duration':3}});g.run(0.2)
        g.sup.estop({'latched':True,'source':'key Esc'});self.assertIsNone(g.c.active);self.assertEqual(g.hw.wheel,{7:0,8:0,9:0})
        r,v=g.call('base_velocity',vx=.05,duration=.5);self.assertEqual(v['status'],'rejected');self.assertIn('e-stop',v['error'])
        r,v=g.call('stop');self.assertFalse(r['isError'])   # stop is always accepted
        g.sup.estop({'latched':False,'source':'released by keyboard r r'})
        r,v=g.call('base_velocity',vx=.05,duration=.5);self.assertEqual(v['status'],'done')
    def test_estop_suspends_posture_retract(self):
        ext={**FakeHardware('A').positions(),**kin.Arm(kin.CAL['A']).raw(np.array([0,0.2,0,0.3,0.123]))}
        g=Rig(pos=ext);g.hw.held={1,2,3,4,5,6};g.sup.estop({'latched':True,'source':'touch'})
        g.run(kin.EXT_MAX_S+2);self.assertEqual(g.c.retracts,0)
        g.sup.estop({'latched':False,'source':'r r'});g.run(1);self.assertEqual(g.c.retracts,0)   # hold timer restarted
        g.run(kin.HOLD_S);self.assertEqual(g.c.retracts,1)
    def test_estop_required_link(self):
        g=Rig();g.sup.estop_required=True;g.sup.tick();self.assertTrue(g.sup.latched.startswith('link'))
        g.sup.estop({'latched':False});g.sup.tick();self.assertIsNone(g.sup.latched)

class EstopTest(unittest.TestCase):
    def test_classify_and_latch(self):
        clk=Clock();l=estop.Latch(clk)
        self.assertIsNone(estop.classify(30,1));self.assertIsNone(estop.classify(1,0))
        self.assertTrue(l.feed(estop.classify(estop.BTN_TOUCH,1),'/dev/input/event1'));self.assertTrue(l.latched)
        self.assertFalse(l.feed(estop.classify(1,1)))
        self.assertFalse(l.feed('r'));clk.t+=3;self.assertFalse(l.feed('r'))   # too slow
        clk.t+=0.5;self.assertTrue(l.feed('r'));self.assertFalse(l.latched)
        self.assertFalse(l.feed('r'))    # r without latch does nothing
    def test_reader_parses_evdev_from_fifo(self):
        with tempfile.TemporaryDirectory() as d:
            p=os.path.join(d,'kbd');os.mkfifo(p);q=queue.Queue();st={}
            estop.Reader(p,q,st).start()
            with open(p,'wb') as f:
                for typ,code,val in [(4,4,30),(1,30,1),(1,57,1),(0,0,0),(1,57,0)]:f.write(struct.pack(estop.FMT,0,0,typ,code,val))
            self.assertEqual(q.get(timeout=2),('stop:key Space',p));self.assertTrue(q.empty())
    def test_unreadable_device_reported(self):
        q=queue.Queue();st={};estop.Reader('/nonexistent/event9',q,st).start()
        for _ in range(50):
            if 'No such' in st.get('/nonexistent/event9',''):break
            threading.Event().wait(0.02)
        self.assertIn('No such file',st['/nonexistent/event9'])

if __name__=='__main__':unittest.main()
