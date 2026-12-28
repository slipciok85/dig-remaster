"running: the same figures, another way to move"
import copy
from slant_cfg import CFG as A
from front_cfg import CFG as F
G=dict(kind='run',stride=900.,mid=.095,off=.275,sink=0.,arm=31.,elbow=(90.,0.),armc=0.,
 pitch=[(0,8),(.035,3),(.07,0),(.13,-2),(.19,-14),(.24,-34),(.275,-49),(.34,-62),(.42,-72),(.50,-77),(.58,-71),(.68,-48),(.78,-18),(.88,2),(.95,9)])
CFG={}
for n in ('low_s','low_f','low_b'):
    c=copy.deepcopy(A[n]); g=dict(c.get('gait',{})); g.update(G); st=g.pop('stride'); c['gait']=g; c['stride']=st; c['lean']=11.; c['twist']=3. if n=='low_b' else 11.; c['hips']=8.; c['tuck']=27.; c['ease']=1.25; c['run']=1; c['legsoft']=(44,12,12); c['armround']=(26,8); c['hipfit']=n=='low_s'; CFG[n+'r']=c
for n in ('low_S','low_N'):
    c=copy.deepcopy(F[n]); g=dict(c.get('gait',{})); g.update(G); c['stride']=g.pop('stride')*.75; g['arm']=24.; g['armc']=0.; c['gait']=g; c['tilt']=.05; c['run']=1; CFG[n+'r']=c
