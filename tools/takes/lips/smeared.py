"python3 smeared.py thr : stretches of drawings whose face is not clear"
import sys,pickle,numpy as np
from takes import *
R=pickle.load(open('sharp.pkl','rb')); O=pickle.load(open('/dev/shm/m/bake.pkl','rb')); T=Takes(); thr=float(sys.argv[1]); N=0
import warnings; warnings.filterwarnings("ignore")
from scipy.ndimage import median_filter
def stretches(thr):
    o=[]
    for i in sorted(R):
        r=R[i]; B,ex,he=O[i]; n=len(r); ex=np.asarray(ex)|np.isin(np.arange(n),list(B)); base=np.median(r[ex][:,0]) if ex.sum()>5 else 406.; q=r[:,0]/base; q[r[:,2]==0]=1; q=median_filter(q,3); bad=(q<thr)&~ex; k=0
        while k<n:
            if bad[k]:
                e=k
                while e<n and bad[e]: e+=1
                if e-k>=3: o.append((i,k,e,float(q[k:e].mean())))
                k=e
            else: k+=1
    return o
if __name__=='__main__':
    S=stretches(thr); print(len(S),'stretches',sum(e-a for _,a,e,_ in S),'drawings')
    for i,a,e,q in S: print('%d:%d-%d(%.2f)'%(i,a,e,q),end='  ')
    print()
