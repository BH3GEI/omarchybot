"""perceive.py pure parts on frozen real frames (tests/fixtures/perceive, copied from evidence/). No model, no bots."""
import unittest,sys,json
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import perceive as P
F=Path(__file__).resolve().parent/'fixtures/perceive'
def img(n):return np.asarray(Image.open(F/f'{n}.jpg').convert('RGB'))
def dep(n):return np.load(F/f'{n}.npz')['d'],json.loads((F/f'{n}.json').read_text())
L=list(P.LABELS)
def sc(**kw):
    s=np.zeros(len(L))
    for k,v in kw.items():s[L.index(k.replace('_',' ') if k!='_chair' else k)]=v
    return s
DUCK_B=[525,319,559,356]  # purple duck on B's deck, B-depth-tilted (wrist camera looking forward)
HANDLE=[290,210,338,248]  # orange valve handle, valve-4-wrist
class Colour(unittest.TestCase):
    def test_ducks_and_valve(self):
        self.assertEqual(P.color_of(img('A-step1'),[381,311,411,345]),'pink')
        self.assertEqual(P.color_of(img('B-face-duck'),[466,316,487,343]),'purple')
        self.assertEqual(P.color_of(img('B-depth-tilted'),DUCK_B),'purple')
        self.assertIn(P.color_of(img("valve-4-wrist"),HANDLE),('orange','red'))
        self.assertIsNone(P.color_of(img('valve-4-wrist'),[100,200,300,300]))  # grey floor
    def test_blank(self):
        self.assertTrue(P.blank(img('B-depth-rgb')));self.assertFalse(P.blank(img('A-step1')))
class Select(unittest.TestCase):
    rgb=img('B-depth-tilted')
    def sel(self,boxes,scores):return P.select(np.array(boxes,float),np.array(scores,float),L,self.rgb)
    def test_colour_breaks_duck_gripper_tie(self):
        # measured case: OWLv2 scores 'robot gripper' above 'rubber duck' on the purple duck; colour says duck
        k,n=self.sel([DUCK_B],[sc(rubber_duck=.10,gripper=.17,robot=.09)])
        self.assertEqual([d['label'] for d in k],['rubber duck']);self.assertEqual(k[0]['color'],'purple')
    def test_duck_without_colour_refused(self):
        k,n=self.sel([[100,200,140,240]],[sc(rubber_duck=.2,robot=.05)])  # grey wall/floor patch
        self.assertEqual(k,[]);self.assertTrue(any('refused rubber duck' in x and 'colour' in x for x in n))
    def test_low_margin_refused(self):
        k,n=self.sel([[20,200,250,400]],[sc(robot=.30,person=.29)])
        self.assertEqual(k,[]);self.assertTrue(n[0].startswith('refused robot') and 'person' in n[0])
    def test_floor_and_sinks(self):
        k,n=self.sel([[20,200,250,400],[300,100,400,300]],[sc(robot=.1),sc(_chair=.6,robot=.1)])
        self.assertEqual(k,[]);self.assertEqual(n,[])
    def test_nms_containment_cap_and_whole_frame(self):
        b=[[20,20,300,400],[25,22,298,398],[50,50,150,150],[0,0,848,480]]+[[400+60*i,10,450+60*i,60] for i in range(5)]
        s=[sc(robot=.5),sc(robot=.45),sc(robot=.4),sc(robot=.6)]+[sc(robot=.3-.01*i) for i in range(5)]
        k,_=self.sel(b,s);rob=[d['bbox'] for d in k if d['label']=='robot']
        self.assertEqual(len(rob),P.PER_LABEL);self.assertEqual(rob[0],[20,20,300,400])
        self.assertNotIn([0,0,848,480],rob);self.assertNotIn([50,50,150,150],rob)
    def test_empty(self):self.assertEqual(self.sel(np.zeros((0,4)),np.zeros((0,len(L)))),([],[]))
class Depth(unittest.TestCase):
    def test_duck_xyz_matches_hand_measurement(self):
        D,K=dep('B-depth-tilted');xyz,sz,why=P.depth_xyz(D,K,DUCK_B)
        np.testing.assert_allclose(xyz,[.152,.12,.624],atol=.015)  # evidence/B-duck-depth.jsonl duck_head/body
        self.assertTrue(.03<sz[0]<.07 and .03<sz[1]<.07)
    def test_half_res_depth_same_answer(self):
        D,K=dep('B-depth-tilted');H=dict(K,fx=K['fx']/2,fy=K['fy']/2,cx=K['cx']/2,cy=K['cy']/2)
        a,_,_=P.depth_xyz(D,K,DUCK_B);b,_,_=P.depth_xyz(D[::2,::2],H,[v/2 for v in DUCK_B])
        np.testing.assert_allclose(a,b,atol=.01)
    def test_refusals(self):
        D,K=dep('B-wrist-live')  # duck in the jaws: closer than the sensor's minimum range
        xyz,_,why=P.depth_xyz(D,K,[502,414,697,480]);self.assertIsNone(xyz);self.assertIn('valid',why)
        D,K=dep('B-depth-tilted')  # person box: person in front of the far windows
        xyz,_,why=P.depth_xyz(D,K,[24,1,259,312]);self.assertIsNone(xyz);self.assertIn('spread',why)
    def test_floor_and_obstacle(self):
        D,K=dep('valve-4-wrist');fl,near=P.obstacles(D,K)
        self.assertAlmostEqual(fl,.39,delta=.03);self.assertAlmostEqual(near,.42,delta=.04)  # the valve, ~4 cm above floor
    def test_flat_floor_is_clear(self):
        K=dict(fx=460.,fy=460.,cx=424.,cy=240.);v,u=np.mgrid[0:480,0:848]
        # camera 0.4 m above a floor tilted 30 deg toward it: z = h / (cos t * (v-cy)/fy + sin t)... build from rays
        t=np.deg2rad(60);ry=(v-240)/460;z=.4/(np.sin(t)+ry*np.cos(t))
        D=np.where(z>0,z*1000,0).astype(np.float32);fl,near=P.obstacles(D,K)
        self.assertAlmostEqual(fl,.4,delta=.01);self.assertIsNone(near)
        D[100:140,400:440]-=80;fl,near=P.obstacles(D,K);self.assertIsNotNone(near)  # an 8 cm bump becomes an obstacle
class Jaws(unittest.TestCase):
    def test_fingers(self):
        l,r=P.jaws(img('B-wrist-live'));self.assertAlmostEqual(l,443,delta=12);self.assertAlmostEqual(r,663,delta=12)
        self.assertTrue(100<np.subtract(*P.jaws(img('valve-4-wrist'))[::-1])<170)
        self.assertIsNone(P.jaws(img('B-depth-tilted')));self.assertIsNone(P.jaws(img('B-depth-rgb')))
    def test_blob(self):
        b=P.blob(img('B-wrist-live'));self.assertTrue(b and b[3]>=470 and 480<b[0]<560)
        self.assertIsNone(P.blob(img('valve-4-wrist')))
class Shape(unittest.TestCase):
    def fake(self,boxes,scores):return lambda rgb,labels:(np.array(boxes,float).reshape(-1,4),np.array(scores,float).reshape(-1,len(labels)))
    def test_wrist_json(self):
        D,K=dep('B-wrist-live');r=P.analyse('B','wrist_rgbd',img('B-wrist-live'),self.fake([],[]),(),D[::2,::2],K,t=1.)
        s=json.dumps(r,separators=(',',':'));self.assertLess(len(s),700)
        o=r['objects'][0];self.assertEqual((o['label'],o['color'],o['src']),('rubber duck','purple','colour blob'))
        self.assertTrue(o['in_jaws']);self.assertNotIn('xyz_cam_m',o);self.assertEqual(r['gripper_open_px'],r['gripper_open_px'] and 220)
        self.assertTrue(any('colour only' in n for n in r['notes']))
    def test_head_is_2d_and_small(self):
        r=P.analyse('A','head_rgb',img('A-step1'),self.fake([[381,311,411,345],[485,199,635,433]],[sc(rubber_duck=.12,robot=.17,gripper=.12),sc(robot=.32)]),t=1.)
        self.assertEqual(sorted(o['label'] for o in r['objects']),['robot','rubber duck'])
        for o in r['objects']:self.assertNotIn('xyz_cam_m',o)
        self.assertNotIn('nearest_obstacle_m',r);self.assertLess(len(json.dumps(r)),500)
        d=[o for o in r['objects'] if o['label']=='rubber duck'][0];self.assertEqual((d['color'],d['center_px']),('pink',[396,328]))
    def test_blank_frame(self):
        r=P.analyse('B','wrist_rgbd',img('B-depth-rgb'),lambda *a:self.fail('detector must not run on blank frames'),t=1.)
        self.assertEqual(r['objects'],[]);self.assertIn('blank',r['notes'][0])
if __name__=='__main__':unittest.main()
