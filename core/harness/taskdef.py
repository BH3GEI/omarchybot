"""Single source of the task success thresholds. Everything that decides "did the task succeed" reads them from here:
the plan's success test, the world model's predicate/progress (imagination), the router's experience prior, run.py,
evalsuite/tasks.py, grasp_bench and the calibration tools. No numpy/mujoco imports: usable from anywhere.

ROTATE_MIN_DEG = 70 for "turn the valve lever up by 90 degrees". Why 70, not 60 or 90:
- the lever's travel is 90 deg (joint limit 95); the turn is a ratchet of 10 deg steps with re-grasps, and the robot
  itself estimates the angle only to +-10 deg, so asking for the full 90 would make the task a coin toss on measurement
  and on the last re-grasp, while the task text ("90 degrees") rules out anything near half;
- 70 deg = 78 % of the travel, i.e. the router's own 80 % rule (verify: ang >= 0.8*deg) rounded down to a whole
  tolerance of 20 deg below the target: the lever is clearly "up", not "partly turned";
- it is the evaluator's number in every earlier result (suite, run.py, grasp_bench >=70 column), so no baseline moves.
The plan's own success.min_deg (LLM-written or taught) is NOT a second source: for kind 'rotated' it is ignored
and replaced by ROTATE_MIN_DEG (normalize()). Other kinds: lifted/moved 3 cm in the plan, the world model and
run.py alike; 'placed' keeps the plan's min_cm (a carry distance, a proxy; see STATUS for the ground-truth rule)."""
ROTATE_MIN_DEG=70.0
LIFT_MIN_CM=3.0
MOVE_MIN_CM=3.0

def threshold(success):
    """the number a rollout's outcome is compared with for this success test"""
    k=success['kind']
    if k=='rotated':return ROTATE_MIN_DEG
    if k=='lifted':return success.get('min_cm',LIFT_MIN_CM)
    if k in('moved','placed'):return success.get('min_cm',MOVE_MIN_CM)
    return 1

def normalize(success):
    """the success test with its threshold replaced by the task definition's (rotated only)"""
    return dict(success,min_deg=ROTATE_MIN_DEG) if success.get('kind')=='rotated' else dict(success)
