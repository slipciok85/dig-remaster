"onboard.py room costume no x y out.jpg [zoom x0 x1 y0 y1]: a picture of 1995 on its board of 1995"
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/crew','/home/claude/work/pup','/home/claude/work/beasts','/home/claude/work/anim']
import numpy as np,cv2,ridge,seq
room,c,nos,X,Y,out=int(sys.argv[1]),int(sys.argv[2]),[int(t) for t in sys.argv[3].split(',')],int(sys.argv[4]),int(sys.argv[5]),sys.argv[6]
import roomsheet; B=roomsheet.pictures()[room]['im'][:,:,::-1].copy(); R=ridge.pictures('match/rm_all'); PAL=seq.colours(c); T=[]
from acts import load
_,P=load(); K=[p['key'] for p in P if p['costume']==c]
print(B.shape)
for n in nos:
    g=B.copy(); q=R.get((c,K[n])); x,y,px,on=q; h,w=on.shape
    ax,ay=int(x)+X,int(y)+Y
    for j in range(h):
        for i in range(w):
            if on[j,i] and 0<=ay+j<g.shape[0] and 0<=ax+i<g.shape[1]: g[ay+j,ax+i]=PAL[px[j,i]][:3][::-1]
    if len(sys.argv)>7: x0,x1,y0,y1=[int(t) for t in sys.argv[7:11]]; g=g[y0:y1,x0:x1]
    g=cv2.resize(g,None,fx=5,fy=5,interpolation=cv2.INTER_NEAREST); T.append(g)
cv2.imwrite(out,np.hstack(T),[1,92])
