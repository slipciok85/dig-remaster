# Where no shadow may fall: beside a ledge there is air, and what is far below. Walkable ground and a little around it stays.
import cv2,numpy as np
LEDGE={3,11,22,24,25,27,29,30,31,32,33,38,39,41,42,43,44,46,48,49,52,53,54,55,56,60,61,62,64,70,73,75,80,81,83,84,89,91,94,95,101,105}
AIR={62:[[(78,66),(112,90),(130,101),(150,108),(200,74),(232,60),(150,56),(90,58)]]}   # a box leads over it, for later in the story
def ground(r,every=False):
    m=np.zeros(r['z'].shape,np.uint8)
    for b in r['boxes'][1:]:
        if (b[:8]<-1000).any() or (b[:8]>3000).any() or (b[8]&0x80 and not every): continue
        cv2.fillPoly(m,[b[:8].reshape(4,2)],1); cv2.polylines(m,[b[:8].reshape(4,2)],True,1,2)
    return m
def holes(k,r,G):
    w=r['w']; T=r['z'].shape[0]; h=np.zeros((T,w),np.uint8)
    if k not in LEDGE: return h
    m=ground(r,True)
    if not m.any(): return h
    H=G-np.mgrid[0:T,0:w][0]; big=cv2.resize(m,(w,T*11//5),interpolation=cv2.INTER_NEAREST) # across counts less than up and down
    d=cv2.resize(cv2.distanceTransform(1-big,cv2.DIST_L2,5),(w,T)); low=np.full(w,-1)
    for x in range(w):
        y=np.where(m[:,x])[0]; low[x]=y.max() if len(y) else -1
    below=(np.mgrid[0:T,0:w][0]>low[None]+2)&(low[None]>=0)
    h=((d>18)&((H<10)|below)).astype(np.uint8)
    for p in AIR.get(k,[]): cv2.fillPoly(h,[np.array(p)],1)
    return h
