"""pump.py as a dynamic node (no HTTP): argv deep hold cycles dur"""
import sys,os
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hub_client import Robot,Rejected
deep,hold,n,d=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4])
r=Robot()
def go(t):
    try:r.go({'kind':'joints','targets':{'6':t},'duration':d});return r.joints()['6']
    except Rejected as e:return 'REJ '+str(e)
for i in range(n):print(i,'in',go(deep),'back',go(hold),flush=True)
