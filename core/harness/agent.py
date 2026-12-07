"""Slow layer: the LLM agent (vision). Called only when the fast paths cannot handle the situation:
  plan()    new task (no skill memory) -> target segment + object motion model + step program + success test
  replan()  after the world model predicts failure for every variant, or after a real attempt failed: same output,
            with the evidence (imagined outcomes, real outcome, what perception saw afterwards).
It never sees the simulator; only the robot's own wrist images with numbered segments (Set-of-Mark) and the table."""
import json,time
import numpy as np
from llm import chat,image_block,json_from,STATS

SYSTEM="""You plan manipulation for a small mobile robot arm (SO-101, 5 joints, single-sided parallel gripper with a
wrist RGB-D camera, on an omni base). You do NOT control joints: a fast closed-loop controller and a physics world
model execute and check your plan. You choose WHAT to act on and HOW the object moves.

Frame: arm base, x forward, y left, z up (cm). The floor is at z = -23 cm.

Images: wrist-camera views. Coloured outlines with numbers are perceived segments: red = object, blue = part of an
object (e.g. a lever on a valve, a handle). The table lists every segment.

Answer with ONE JSON object, no prose outside it:
{"target": "<segment id to grasp/push>",
 "object": {"motion": "free" | "hinge" | "fixed",            // free = can be picked up; hinge = turns about a pivot
            "pivot": "far_end" | "near_end" | "<segment id>",  // hinge only: which end of the target stays put (far = away from the robot)
            "direction": "up" | "down" | "left" | "right" | "away" | "toward"},  // hinge only: where the grasped point should move
 "steps": [ {"op": "grasp", "approach": "auto"},             // auto lets the world model pick top/steep/side
            {"op": "turn", "deg": 90}                        // hinge: rotate by deg in object.direction
            | {"op": "lift", "dz": 0.06}                     // metres
            | {"op": "move", "dx": 0, "dy": 0.05, "dz": 0}   // metres, while holding
            | {"op": "push", "dir": [0, 1], "dist": 0.05}    // no grasp: push the target along dir (x,y) by dist m
            | {"op": "release"} | {"op": "retreat"} ],
 "success": {"kind": "rotated", "min_deg": 70} | {"kind": "lifted", "min_cm": 3} | {"kind": "moved", "min_cm": 3}
             | {"kind": "placed", "min_cm": 10},  // carry the object to another place and let go (grasp, lift, move by (destination centre - target centre) read from the table, converted cm -> m, then lower a little, release, retreat)
 "why": "<one sentence>"}
Keep programs short. Always end a grasp program with release + retreat unless the task is to hold/lift something."""

def _views(views):
    blocks=[]
    for k,(img,cap) in enumerate(views):blocks+=[{'type':'text','text':f'View {k+1}: {cap}'},image_block(img)]
    return blocks
def plan(task,views,table,history=None,max_tokens=12000):
    content=_views(views)+[{'type':'text','text':f'Segments:\n{table}\n\nTask: {task}'+
        (('\n\nPrevious attempts (most recent last):\n'+history+'\nChange only what the evidence says was wrong (pivot, direction, op, or the target if it is clearly not the object the task names). '
          'Reach, grip and slip failures are handled by the controller: do not switch to a different object because of them. '
          'Segment ids are renumbered after every survey, so identify the object again by colour, size and position.') if history else '')+
        '\n\nReturn the JSON plan.'}]
    t=time.time()
    for k in range(2):
        txt=chat(content,system=SYSTEM,max_tokens=max_tokens)
        try:p=json_from(txt);break
        except ValueError:
            if k:raise
            content=content+[{'type':'text','text':'Your previous answer had no complete JSON object. Reply with the JSON object only.'}]
    p['_llm_s']=round(time.time()-t,1)
    p['target']=str(p['target']);return p
