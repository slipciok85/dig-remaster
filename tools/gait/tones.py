"the base tones of every painting: shirt, boots, trousers, skin"
import numpy as np,cv2,sys,collections,pickle
from view import art,arts,poses
def flat(i):
    q=arts()[i][1]
    if q is None: return None
    q=q[0]; a=q[...,3]>250; return q[...,:3].astype(int),a
def mode(c):
    "the most common tone, as the mean of what lies near it"
    if len(c)<250: return None
    k=(c>>2); u,n=np.unique(k,axis=0,return_counts=True); # smooth a little
    best=u[np.argmax([n[(np.abs(u-x).max(1)<=1)].sum() for x in u[np.argsort(-n)[:12]]])] if False else u[np.argsort(-n)[:12]][np.argmax([n[(np.abs(u-x).max(1)<=1)].sum() for x in u[np.argsort(-n)[:12]]])]
    m=(np.abs(k-best).max(1)<=1); return c[m].mean(0)
def tones(i):
    f=flat(i)
    if f is None: return None
    q,a=f; r,g,b=q[...,0],q[...,1],q[...,2]; h=len(q); y=np.mgrid[:h,:q.shape[1]][0]; mx,mn=q.max(2),q.min(2)
    navy=a&(b>r+8)&(b>g+6)&(mx<120)&(mx>26); orange=a&(r>120)&(g<r*.62)&(b<r*.25); skin=a&(r>150)&(g>r*.5)&(g<r*.82)&(b>r*.38)&(b<r*.75); grey=a&(mx>105)&(mx-mn<60)&(b>=r)&(mx<210)
    return dict(navy=(mode(q[navy]),int(navy.sum())),orange=(mode(q[orange]),int(orange.sum())),skin=(mode(q[skin]),int(skin.sum())),grey=(mode(q[grey]),int(grey.sum())))
if __name__=='__main__':
    T={i:tones(i) for i in range(len(arts()))}; pickle.dump(T,open('/tmp/tones.pkl','wb'))
