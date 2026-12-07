"""Per-task progress measure for the viewer: what the twin's ground truth says about how far the task is.
Used by render.py (series over sim time, needs the MuJoCo model), build_episode.py / play.py (labels).
  key   row['info'] key the suite scored on          lab/unit  axis label                      thr  success line on the plotted series
  lo/hi plotted y range                              ser       series function (render.py only)
Values are in 'higher is better' terms so one chart serves every task."""
import math
def _joint(name,scale):
    def f(m,d,J,q,ctx):return float(q[J[name]])*scale
    return f
def _cup(m,d,J,q,ctx):   # cup travel toward the zone (+x of the arm frame ~ pushing direction), cm
    ctx.setdefault('x0',float(d.body('cup').xpos[0]));return (float(d.body('cup').xpos[0])-ctx['x0'])*100
def _stack(m,d,J,q,ctx):   # block height above the base top, cm (success >= 0.9)
    ctx.setdefault('half',float(d.body('base').xpos[2]));return (float(d.body('block').xpos[2])-float(d.body('base').xpos[2])-ctx['half'])*100
def _slide(m,d,J,q,ctx):return -float(q[J['slide']])*100
TM={
 'valve_turn':dict(key='valve_deg',lab='阀门转角',unit='°',thr=70,lo=-5,hi=100,grid=[0,30,60,90],ser=_joint('valve',180/math.pi),crit='转角 ≥ 70°',noun='真值'),
 'door_push':dict(key='door_deg',lab='门打开角度',unit='°',thr=40,lo=-5,hi=110,grid=[0,40,80],ser=_joint('hinge',180/math.pi),crit='开角 ≥ 40°',noun='真值'),
 'drawer_pull':dict(key='open_cm',lab='抽屉拉出',unit=' cm',thr=8,lo=-1,hi=17,grid=[0,5,10,15],ser=_slide,crit='拉出 ≥ 8 cm',noun='真值'),
 'button_press':dict(key='press_mm',lab='按钮按下',unit=' mm',thr=10,lo=-1,hi=13,grid=[0,4,8,12],ser=_joint('press',1000),crit='按下 ≥ 10 mm',noun='真值'),
 'cup_push':dict(key='dist_zone_cm',lab='杯子推进',blab='杯子距目标区',unit=' cm',thr=3.5,lo=-2,hi=20,grid=[0,5,10,15],ser=_cup,crit='杯子进绿色区域（约推进 3.5 cm 起）且立着',noun='真值'),
 'stack_blocks':dict(key='dz_cm',lab='木块高出底座',unit=' cm',thr=0.9,lo=-1,hi=9,grid=[0,3,6],ser=_stack,crit='木块落在底座上方、已松手',noun='真值'),
}
GEN=['door_push','cup_push','drawer_pull','button_press','stack_blocks']
def meta(task):
    t=TM.get(task,TM['valve_turn']);return {k:v for k,v in t.items() if k!='ser'}
