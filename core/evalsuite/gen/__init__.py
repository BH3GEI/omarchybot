"""Prompt-generated tasks, registered only when SUITE_GEN=1 (evalsuite/tasks.py imports this). They are NOT in suite.py's default task list."""
from . import defs
from .common import axis_value
def draw(scene,seed,spec):
    """per-seed difficulty value for a gen scene -> {axis: value, 'u': u}; {} at level 0"""
    t=next(k for k,v in defs.GEN.items() if 'gen_'+k==scene);g=defs.GEN[t];a,nom,ext=g['axis']
    if not spec:return {}
    v,u=axis_value(g['idx'],seed,spec,nom,ext);return {a:v,'u':u}
def register(T,scenes):
    for k,g in defs.GEN.items():
        T.TASKS[k]={'kind':'harness','text':g['text'],'limits':{'sim_s':600,'cmds':600,'attempts':3},'gen':True,
                    'doc':open(__file__.rsplit('/',1)[0]+f'/prompts/{k}.md').read().strip().replace('\n',' ')}
        T.CONFIG[k]={'scene':'gen_'+k};T.CHECKS[k]=(g['check'],g['fail']);T.FAILURE_TYPES[k]=g['fails']
        scenes.REGISTRY['gen_'+k]=(lambda g:lambda rng:g['scene'](rng,scenes.HARD))(g)
    scenes.register()
