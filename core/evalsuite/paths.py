"""The four routing paths of the harness, as ablations, plus 'full'. Each is a configuration of router.Harness (and of
nav.NavHarness for find_avoid), so the numbers say what each mechanism contributes on its own.

  memory  replay: the stored plan + winning variant, re-bound to the scene by segment descriptor. No world model, one
          attempt, no LLM. (The skill memory file is seeded from plans/<task>.json, made by `suite.py teach`.)
  wm      the plan from the library with NO stored variant: IK screening + physics imagination picks the variant.
          One attempt, no LLM.
  retry   the plan from the library, no world model: IK-screened variants tried in order; a failed attempt re-surveys,
          re-binds the target and tries the next variant (up to 3 attempts). No LLM.
  llm     nothing stored: the agent (LLM) writes the plan from the wrist views, world model on, up to 3 attempts, up to
          3 LLM calls. This is the harness as it behaves on a new task.
  react   (extra, opt-in) RoboWild react_move baseline (harness/react.py): the LLM drives the arm directly from RGB images
          with two tools, move_robot (absolute grasp-point pose + gripper, our IK) and done. No skills, memory or world
          model; up to 100 model calls.
  full    (extra) memory + world model + retries, no LLM: what the harness does once a task is known.
"""
PATHS={
 'memory':{'library':'plan+variant','wm':False,'attempts':1,'llm':0},
 'wm':    {'library':'plan','wm':True,'attempts':1,'llm':0},
 'retry': {'library':'plan','wm':False,'attempts':3,'llm':0},
 'llm':   {'library':None,'wm':True,'attempts':3,'llm':3},
 'full':  {'library':'plan+variant','wm':True,'attempts':3,'llm':0},
 'react': {'library':None,'wm':False,'attempts':1,'llm':100},
}
CORE=['memory','wm','retry','llm']
# twin-amp: code-as-policy (harness/codepol.py). Registered only with DORA_CODEPOL=1, so with the switch off PATHS (and
# every run's meta.json) is exactly twin-llm's.
#   codepol      the LLM writes Python against the robot API (survey, skills, IK preview, verify, scene-model fixes); no
#                skill library; up to DORA_CODEPOL_CALLS (16) model calls
#   codepol_mem  the stored code skill for the task runs first with no model call; the LLM takes over only if it fails
import os as _os
if _os.environ.get('DORA_CODEPOL','0') not in ('0','off',''):
    PATHS['codepol']={'library':None,'wm':False,'attempts':1,'llm':16}
    PATHS['codepol_mem']={'library':None,'wm':False,'attempts':1,'llm':16}
