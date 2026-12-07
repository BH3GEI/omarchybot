"""Task definitions. Each task states: scene (by name, see CONFIG), how the initial condition is randomised (the scene
function, driven by the seed), the success test (read from the twin's ground truth, never from the robot's own
perception), step and time limits, and the failure types a failed episode can be filed under.

Seeds: TRAIN and HELDOUT never overlap. Develop and tune on TRAIN; report on HELDOUT.

To use another scene for a task (e.g. a room scene someone added to sim/twin.py SCENES), change one line in CONFIG."""
import math
import numpy as np
import sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent.parent/'harness'))
import taskdef   # the success thresholds live there, once
TABLE_Z=0.0    # keep equal to scenes.TABLE_Z
SLAB_H=float(__import__("os").environ.get("SUITE_SLAB_H","0.08"))   # keep equal to scenes.SLAB_H

TRAIN=range(0,200)
HELDOUT=range(1000,1200)

# one line per task: the scene it runs in. A scene is any key of twin.SCENES (suite scenes are registered by scenes.py).
CONFIG={
  'valve_turn':   {'scene':'suite_valve'},
  'pick_place':   {'scene':'suite_pickplace'},
  'find_avoid':   {'scene':'suite_findavoid'},   # tabletop stand-in
  'find_avoid_room':{'scene':'suite_findavoid_room'},   # the office room scene (twin.SCENES['room']) + duck + obstacles
}
FAILURE_TYPES={
  'valve_turn':['crash','timeout','llm_error','no_plan','no_turn','partial_turn','skill:*','false_claim','verify_miss'],
  'pick_place':['crash','timeout','llm_error','no_plan','no_pick','dropped','missed_zone','still_held','knocked','skill:*'],
  'find_avoid':['crash','timeout','llm_error','no_plan','not_found','wrong_target','collision','out_of_reach','no_route','skill:*'],
  'find_avoid_room':['crash','timeout','llm_error','no_plan','not_found','wrong_target','collision','out_of_reach','no_route','skill:*'],
  'handle_grasp':['not_found','unreachable','abort','miss','crash','timeout','no_episode'],
}
# the paths (see paths.py): which tasks they apply to
TASKS={
 'valve_turn':{
   'kind':'harness','text':'Turn the orange valve lever up by 90 degrees.',
   'limits':{'sim_s':600,'cmds':600,'attempts':3},
   'doc':'Valve with a lever; lever root jittered +-1.5 cm x/y, +-1 cm z; random joint-zero error N(0,0.04 rad) on joints 2-4. '
          'Success: lever angle >= taskdef.ROTATE_MIN_DEG (70) deg (twin joint). Failure: no_turn (<5 deg), partial_turn, or a skill error type.'},
 'pick_place':{
   'kind':'harness','text':'Pick up the purple block and put it on the green square.',
   'limits':{'sim_s':600,'cmds':600,'attempts':3},
   'doc':'120 g purple 8x2x8 cm block on the floor, green 13 cm square 17 cm to its left; block +-1.5 cm, block yaw +-0.6 rad, offset +-2 cm. '
          'Success (after 1.5 s settling): block centre inside the square, resting (z < 5 cm), not in the jaws. '
          'Failure: no_pick (block <1 cm from start), dropped (carried but outside the square), missed_zone, still_held, knocked.'},
 'find_avoid':{
   'kind':'nav','text':'Find the purple rubber duck and drive the base to where the arm can reach it, without touching anything else.',
   'limits':{'sim_s':400,'cmds':150,'attempts':3},
   'doc':'Purple duck 57-70 cm ahead (out of the first reach), 3 obstacles (free bodies, 0.3 kg, red/blue/yellow): one blocks the straight start, '
          'one narrows a side of the final footprint, one sits behind/beside the duck. A layout is accepted only if navcore finds a route with a 6 cm margin from the TRUE positions. '
          'Success: duck in the arm frame at x in [0.15,0.27] m, |y| <= 0.06 m; no contact of the robot with an obstacle and every obstacle moved < 1.5 cm. '
          'Failure: collision, out_of_reach, not_found, wrong_target, no_route, false_claim.'},
 'handle_grasp':{
   'kind':'newbot','text':'Close the jaws on the orange handle (bot A, newbot stack).',
   'limits':{'wall_s':420,'attempts':1},
   'doc':'A on its deck, white pipe + valve + 15 cm flat orange handle; valve position x 0.39 +-2.5 cm (handle inside the arm envelope), y +-2 cm, yaw +-0.2 rad; '
          'camera mount error 2 deg / 1 cm (newbot_twin default), joint error N(0,0.03). Prior from depth (+-1 cm noise). One contact attempt. '
          'Success: at the "closed" key frame both fingers touch the handle (judge.py truth rule). Failure: not_found, unreachable, abort, miss.'},
}

def scene_of(task):return CONFIG[task]['scene']

# ----------------------------------------------------------------------------------------------- success tests
def _b(t,name,key='world'):return np.asarray(t['bodies'][name][key],float)

def check_valve(t0,t1,aux):
    d=float(t1.get('valve_deg',0));return d>=taskdef.ROTATE_MIN_DEG,{'valve_deg':round(d,1)}
def fail_valve(t0,t1,aux,info):
    d=info['valve_deg'];return 'no_turn' if d<5 else 'partial_turn'

ZONE_HALF=0.065
SLAB_REST=SLAB_H/2+0.012+0.01   # block centre height when it stands on the floor or on the 12 mm square (+1 cm): not held up
def check_pick_place(t0,t1,aux):
    z=_b(t1,'zone');p=_b(t1,'block');d0=np.linalg.norm(p[:2]-_b(t0,'block')[:2])
    inside=bool(abs(p[0]-z[0])<=ZONE_HALF and abs(p[1]-z[1])<=ZONE_HALF)
    held='block' in t1.get('contacts_gripper',[]);rest=bool(p[2]-TABLE_Z<SLAB_REST)
    return inside and rest and not held,{'dist_zone_cm':round(float(np.linalg.norm(p[:2]-z[:2]))*100,1),'moved_cm':round(float(d0)*100,1),'held':held,'z_cm':round(float(p[2]-TABLE_Z)*100,1)}
def fail_pick_place(t0,t1,aux,info):
    if info['held']:return 'still_held'
    if info['moved_cm']<1:return 'no_pick'
    if info['dist_zone_cm']<=18:return 'missed_zone'   # carried to the right place, off by a few cm
    return 'dropped' if aux.get('ever_held_block') else 'knocked'

REACH_X=(0.15,0.27);REACH_Y=0.06
def check_find_avoid(t0,t1,aux):
    p=_b(t1,'duck','arm');inreach=bool(REACH_X[0]<=p[0]<=REACH_X[1] and abs(p[1])<=REACH_Y)
    moved=[n for n in t1['bodies'] if n.startswith('obst') and np.linalg.norm(_b(t1,n)[:2]-_b(t0,n)[:2])>0.015]
    hits=sorted(aux.get('hits',[]))
    return inreach and not moved and not hits,{'duck_arm_cm':[round(float(v)*100,1) for v in p],'in_reach':inreach,'hits':hits,'moved':moved}
def fail_find_avoid(t0,t1,aux,info):
    if info['hits'] or info['moved']:return 'collision'
    return 'out_of_reach'

TASKS['find_avoid_room']=dict(TASKS['find_avoid'],doc='Same as find_avoid but in the office room scene (walls, furniture, window sill from B\'s lidar map). Duck x -0.12..0.26, y 0.40..0.58 in the free pocket left of the start pose '
  '(the sill blocks the way ahead), 2 loose obstacles; layout accepted only if navcore finds a 6 cm-margin route among the TRUE room points and obstacles. '
  'Success: as find_avoid, and the robot also must not touch the room (walls, furniture, sill; floor cables < 6 cm excepted).')
CHECKS={'valve_turn':(check_valve,fail_valve),'pick_place':(check_pick_place,fail_pick_place),'find_avoid':(check_find_avoid,fail_find_avoid),'find_avoid_room':(check_find_avoid,fail_find_avoid)}

if __import__('os').environ.get('SUITE_GEN'):   # prompt-generated tasks (evalsuite/gen): opt-in, not in the default list
    import evalsuite.scenes as _sc,evalsuite.gen as _g;_g.register(__import__(__name__,fromlist=['x']),_sc)
