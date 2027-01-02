from smeared import *
import warnings; warnings.filterwarnings('ignore')
S=[s for s in stretches(.85) if s[0] not in (287,364,344)]; M=[]
for i,a,e,q in S:
    B,ex,he=O[i]; good=np.asarray(ex)|np.isin(np.arange(len(R[i])),list(B)); n=len(good)
    while a>0 and not good[a-1] and R[i][a-1,0]<400 and (not np.asarray(he)[a-1]): a-=1
    while e<n and not good[e] and R[i][e,0]<400 and (not np.asarray(he)[e]): e+=1
    if M and M[-1][0]==i and a-M[-1][2]<=8 and not good[M[-1][2]:a].any(): M[-1][2]=max(e,M[-1][2])
    else: M.append([i,a,e])
print(' '.join('%d:%d:%d'%tuple(m) for m in M)); print(len(M),sum(e-a for _,a,e in M),file=sys.stderr)
