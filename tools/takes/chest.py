"""Low leans over the edge of the big chest (231): he is behind its back wall, only his arm reaches down before it. python3 chest.py -> out/act_low_front46.0.npz
from the film front7.0: below the line of the wall nothing is left but the arm that he reaches down with. The line moves in the drawing, he comes up as he bends down, see up()"""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2
from scipy import ndimage as nd
O='/home/claude/work/drawn/out/'; EDGE=-27.4; FX,FY=1.10,1.15
def up(n): return float(np.interp(n,[0,5,8,11,14,18,21],[-.5,-1.3,-4.5,-7.,-10.,-12.,-13.])) # where his ground is, in pixels of the game
def skin(q):
    r,g,b,a=[q[...,k].astype(np.float32) for k in range(4)]; return (a>100)&(r>105)&(b>.30*r)&(g>.38*r)&(g<.82*r)&(r-b>30)
TAKES=29 # from this drawing on there is one in his hand
def held(q,arm,n):
    "a crystal of our own (gem.py) in the hand at the end of the arm: his fingers are before it"
    import gem
    gem.code=lambda c:np.float32(c); gem.DARK,gem.MID,gem.LIGHT,gem.HIGH=[np.float32(c) for c in ((74,150,40),(138,226,84),(206,255,138),(252,255,216))] # as bright as those in the chest
    ys,xs=np.nonzero(arm); low=ys.max(); tip=xs[ys>low-26]; c=(float(tip.min()+tip.max())/2+1.,low+5.); k=gem.crystal(q.shape[:2],c,float(np.interp(n,[29,40,50],[-16,-6,4])),r=15.).astype(np.float32); a=q[...,3:].astype(np.float32)/255
    # an ink line lies where fingers and crystal meet, as it is around both; what is under the drawing shows only where that has nothing
    p=q.astype(np.float32); p[...,:3]*=a; o=p+k*(1-a); al=np.maximum(o[...,3:],1.); o[...,:3]=o[...,:3]*255/al; return o.round().clip(0,255).astype(np.uint8)
def make():
    z=dict(np.load(O+'act_low_front7.0.npz')); D=z['D'].copy(); b=z['box']; T=[]
    for n,q in enumerate(D):
        m=min(n,54-n) if n>27 else n; row=(EDGE-up(m))*8*FY-b[1]; i=int(np.floor(row)); s=skin(q); s=cv2.morphologyEx(s.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))>0
        below=np.zeros(s.shape,bool); below[max(0,i-2):]=True; keep=np.zeros(s.shape,bool); l,k=nd.label(s)
        # the arm that goes down furthest is the one that he reaches with: from the finger tips up, row by row. Where the other hand touches it, it stays as wide as it was
        c=[(np.nonzero(l==j)[0].max(),j) for j in np.unique(l[below&s]) if j and (l==j).sum()>=200]
        if c:
            low,j=max(c); m=l==j; W=[]; run=None
            for v in range(low,max(0,i-3),-1):
                u=np.nonzero(m[v])[0]
                if not len(u): break
                R=np.split(u,np.nonzero(np.diff(u)>2)[0]+1)
                if run is None: r=(R[0][0],R[-1][-1])
                elif low-v<46: r=(min(q_[0] for q_ in R if q_[-1]>=run[0]-14 and q_[0]<=run[1]+14) if any(q_[-1]>=run[0]-14 and q_[0]<=run[1]+14 for q_ in R) else run[0],max([q_[-1] for q_ in R if q_[-1]>=run[0]-14 and q_[0]<=run[1]+14] or [run[1]])) # fingers
                else:
                    q_=max(R,key=lambda q_:min(q_[-1],run[1])-max(q_[0],run[0])); r=(q_[0],q_[-1]); w=np.median(W[-14:]) if len(W)>8 else 999
                    if r[1]-r[0]>1.10*w+1: r=(max(r[0],run[0]-1),min(r[1],run[1]+1))
                if low-v>=46: W.append(r[1]-r[0])
                keep[v,r[0]:r[1]+1]=m[v,r[0]:r[1]+1]; run=r
        if not 4<=n<=50: keep[:]=False # both arms behind it
        if keep.any(): # no crumbs at its edges
            keep=cv2.morphologyEx(keep.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)); keep=cv2.morphologyEx(keep,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))>0; l,k=nd.label(keep)
            if k>1: keep=l==1+int(np.argmax(nd.sum(np.ones(l.shape),l,range(1,k+1))))
        arm=keep; far=nd.distance_transform_edt(~arm) if arm.any() else np.full(arm.shape,99.); band=np.clip(3.4-far,0,1) # with the line around it, as thick as it is drawn, and nothing of what lies beside it
        dark=q[...,:3].astype(int).max(2)<92; line=np.where(arm,1.,np.where(dark|(q[...,3]<250),band,0.))
        # where no line is there because something else touched the arm, there is one now
        D[n]=np.where((below&~arm&(band>0)&~dark&(q[...,3]>=250))[...,None],np.dstack([np.full(arm.shape,v,np.uint8) for v in (24,18,22)]+[np.full(arm.shape,255,np.uint8)]),q); line=np.where(below&~arm&(band>0),band,line)
        fade=np.clip(np.arange(q.shape[0])-row+.5,0,1)[:,None]; a=np.where(below,np.maximum(1-fade,line),1.); D[n]=np.where(a[...,None]<1,np.concatenate([D[n][...,:3],(D[n][...,3:]*a[...,None]).round().astype(np.uint8)],2),D[n])
        l,k=nd.label((D[n][...,3]>24)&below,np.ones((3,3)))
        if k>1: # nothing is left beside the arm
            c=nd.sum(np.ones(l.shape),l,range(1,k+1)); D[n][(l>0)&(l!=1+int(np.argmax(c)))&(np.arange(l.shape[0])[:,None]>i+3)]=0
        if TAKES<=n<=50 and arm.any(): D[n]=held(D[n],arm,n)
        T.append((n,round(row),int(keep.sum())))
    # he comes up as he bends down: that is in the drawing, too, so that the line of the wall is the same in all of them, whatever lies between two
    J=z['J'].copy()
    for n in range(len(D)):
        by=int(round((up(min(n,54-n) if n>27 else n)-up(0))*8*FY)); J[n,:,1]+=by
        if by: D[n]=np.concatenate([D[n][-by:],np.zeros_like(D[n][:-by])]) if by<0 else np.concatenate([np.zeros_like(D[n][:by]),D[n][:-by]])
    z['D']=D; z['J']=J; np.savez(O+'act_low_front46.0.npz',**z); print(T[::6])
if __name__=='__main__': make()
