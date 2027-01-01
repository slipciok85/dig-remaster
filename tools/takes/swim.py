"""the film in which he swims: two men in it, one level and one upright -> two films, each with one of them. The first picture of the first one is how he stands, for the size and the colours
python3 swim.py: eleven/act_low_swim27.mp4 -> eleven/act_low_side27.mp4, eleven/act_low_slant27.mp4"""
import sys; sys.path[:0]=['/home/claude/work/drawn']
import key,cv2,numpy as np
from tool import D,green,write,GREEN
def apart(F):
    n,h,w=F.shape[:3]; A=np.zeros_like(F)+GREEN; B=A.copy(); was=None
    for i,a in enumerate(F):
        m=~green(a); k_,l,s,c=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8); big=[k for k in range(1,k_) if s[k,4]>4000]
        if len(big)==2: p,q=sorted(big,key=lambda k:c[k][0]); P,Q=l==p,l==q
        else: print(i,'they touch',len(big)); P,Q=was[0]&m,m&~was[0]
        for k in range(1,k_):
            if k not in big and s[k,4]>40: d=[np.abs(np.nonzero(z)[1]-c[k][0]).min() for z in (P,Q)]; (P if d[0]<d[1] else Q)[l==k]=True
        g=lambda z:cv2.dilate(z.astype(np.uint8),np.ones((3,3),np.uint8))>0
        A[i][g(P)]=a[g(P)]; B[i][g(Q)&~P]=a[g(Q)&~P]; was=(P,Q)
    return A,B
if __name__=='__main__':
    F=key.frames(D+'eleven/act_low_swim27.mp4'); A,B=apart(F); s=key.frames(D+'eleven/act_low_side1.mp4')[0].copy(); s[:,512:]=GREEN; m=~green(s); xs=np.nonzero(m.any(0))[0]; print('he stands at',xs.min(),xs.max(),np.nonzero(m.any(1))[0][[0,-1]]); a=np.zeros_like(s)+GREEN; dx=360-(xs.min()+xs.max())//2; a[:,max(0,dx):]=s[:,:s.shape[1]-dx]; write('act_low_side27',[a]+list(A)); write('act_low_slant27',list(B))
