"seqsheet.py costume anim out.jpg [dir] [cols] [w]: the pictures of a scene of 1995 in their order, whole, in the colours of the place"
import sys,os; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/crew','/home/claude/work/pup','/home/claude/work/beasts']
import numpy as np,cv2,ridge,seq
c,a,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; D=int(sys.argv[4]) if len(sys.argv)>4 else 180; cols=int(sys.argv[5]) if len(sys.argv)>5 else 10; W=int(sys.argv[6]) if len(sys.argv)>6 else 240
R=ridge.pictures('match/rm_all'); L=[l for r,a_,d,l in seq.real()[c] if a_==a and d==D][0]; PAL=seq.colours(c); Q=[R.get((c,k)) for k,n in L]; G=[q for q in Q if q is not None]
x0=min(int(q[0]) for q in G); y0=min(int(q[1]) for q in G); x1=max(int(q[0])+q[3].shape[1] for q in G); y1=max(int(q[1])+q[3].shape[0] for q in G); T=[]
for i,q in enumerate(Q):
    g=np.full((y1-y0,x1-x0,3),(90,80,60),np.uint8)
    if q is not None: x,y,px,on=q; r=g[int(y)-y0:int(y)-y0+on.shape[0],int(x)-x0:int(x)-x0+on.shape[1]]; r[on>0]=PAL[px[on>0]][:,:3][:,::-1]
    g=cv2.resize(g,(W,int(W*(y1-y0)/(x1-x0))),interpolation=cv2.INTER_AREA); cv2.putText(g,'%d:%d'%(i,L[i][1]),(3,12),0,.4,(0,255,255),1); T.append(g)
while len(T)%cols: T.append(np.zeros_like(T[0]))
I=np.vstack([np.hstack(T[r:r+cols]) for r in range(0,len(T),cols)]); cv2.imwrite(out,I,[1,88]); print(c,a,len(L),(x0,y0,x1,y1),I.shape)
