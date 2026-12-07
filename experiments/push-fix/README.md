# push-fix (WIP, not merged)

Goal: make the `push` skill work with the camera housing and cup collision bodies enabled (`DORA_TWIN_COLL=cam,cup`),
so that the physically correct collision model can become the default.

State: unfinished. Two development rounds scored 0/36: at the low contact point (x ≈ 0.21–0.29 m) the arm has no IK
solution. Next idea: move the base forward, or change the contact height / pitch.

Contents
- `twin-push.patch`: changes to `core/harness/{executor,router,skills,watcher}.py` (low push with the camera housing trailing,
  push-travel check in verify, watcher passes `release` when the object is not re-found). Apply from the repo root:
  `git apply experiments/push-fix/twin-push.patch`
- `pushx/ev.sh`, `pushx/ikprobe.py`: evaluation driver and IK reachability probe used during development.
