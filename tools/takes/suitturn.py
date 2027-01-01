"""somebody in a flying chair turns round: eleven/act_suits_turn50.mp4 and 51 -> out/<person>suit_turn.npz: fb_D the drawings from the front (0 degrees) by the left side (90) to the back (180), fb_deg which way each one looks
python3 suitturn.py low brink maggie. Every eighth of a turn was drawn from one painting of the game to the next one, so that a turn may end at each of them"""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2,time
from key import *
from canon import pre,straight,warp,FX,FY,colours
from suits import S,ART,PLACE,nocross
W,H=760,800; R=np.float32((380,700)); EACH=10; FILMS={}
# film, which fifth of it, and as far as that: the first three turned farther than they should, and came back
PARTS={'low':((50,0),(50,3),(51,1),(51,4)),'brink':((50,1),(50,4),(51,2),(51,4)),'maggie':((50,2),(51,0),(51,3),(51,4))}
gray=lambda q:cv2.GaussianBlur((q[...,:3]@np.float32((.3,.5,.2))+(255-q[...,3])*.45)/255,(0,0),2.0).astype(np.float32)
def box_(a): ys,xs=np.nonzero(a>127); return xs.min(),ys.min(),xs.max()+1,ys.max()+1
def own(film,k):
    if film not in FILMS: FILMS[film]=frames('/home/claude/work/drawn/eleven/act_suits_turn%d.mp4'%film)
    F=FILMS[film]; n,h,w=F.shape[:3]; x0,x1=k*w//5,(k+1)*w//5; P=[]
    for f in F: c=np.round(cut(f[:,x0:x1],green(f))).astype(np.uint8); q,l,st,_=cv2.connectedComponentsWithStats((c[...,3]>0).astype(np.uint8),connectivity=8); keep=np.isin(l,[j for j in range(1,q) if st[j,4]>900]); P.append(nocross(c*keep[...,None]))
    return np.stack(P)
def painting(p,s):
    a=S.art(ART[p][s],0).astype(np.float32); px,py=PLACE[ART[p][s]]; q=np.dstack([np.where(a[...,3:]>0,a[...,:3]/np.maximum(a[...,3:]/255,1e-3),0).clip(0,255),a[...,3]]); return warp(pre(q),np.float32([[FX,0,R[0]+px*8*FX],[0,FY,R[1]+py*8*FY]]),(W,H))
def fit(q,T):
    A,B=box_(T[...,3]),box_(q[...,3]); sx,sy=(A[2]-A[0])/(B[2]-B[0]),(A[3]-A[1])/(B[3]-B[1]); M=np.float32([[sx,0,A[0]-B[0]*sx],[0,sy,A[1]-B[1]*sy]]); f=warp(pre(q),M,(W,H)); mm=cv2.dilate((T[...,3]>10).astype(np.uint8),np.ones((15,15),np.uint8))*255; cc,Q=cv2.findTransformECC(gray(T),gray(f),np.eye(2,3,dtype=np.float32),cv2.MOTION_AFFINE,(3,200,1e-6),mm,3); I_=cv2.invertAffineTransform(Q); I_[0,1]=I_[1,0]=0; return cc,(np.vstack([I_,[0,0,1]])@np.vstack([M,[0,0,1]]))[:2].astype(np.float32)
def tones(T,two):
    "from the colours of the film to those of the painting, each of the three for itself: his suit is grey and white, and what little is red or gold must not lose its colour"
    ok=(T[...,3]>250)&(two[...,3]>250); e=cv2.erode(ok.astype(np.uint8),np.ones((5,5),np.uint8))>0; gx=np.abs(cv2.Sobel(np.ascontiguousarray(T[...,:3].mean(2)),cv2.CV_32F,1,0))+np.abs(cv2.Sobel(np.ascontiguousarray(T[...,:3].mean(2)),cv2.CV_32F,0,1)); e&=gx<40; e&=(np.ptp(T[...,:3],2)<34)&(np.ptp(two[...,:3],2)<40); K=np.zeros((3,4),np.float32)
    for c in range(3):
        x,y=two[e][:,c],T[e][:,c]
        for _ in range(4):
            a,b=np.polyfit(x,y,1); r=np.abs(a*x+b-y); g=r<max(8,np.percentile(r,80)); x,y=x[g],y[g]
        K[c,c],K[c,3]=a,b
    return K
def way(P):
    "how far each frame has come on: as much as it differs from the one before"
    s=np.stack([cv2.resize(pre(p),None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA) for p in P]); d=np.abs(np.diff(s,axis=0)).mean((1,2,3)); return np.r_[0,np.cumsum(np.maximum(d-np.percentile(d,8),0))]
def one(p):
    t0=time.time(); D=[]; deg=[]; told=[]
    for s,(film,k) in enumerate(PARTS[p]):
        P=own(film,k); n=len(P); T0,T1=painting(p,s),painting(p,s+1); c0,M0=fit(P[0],T0); c1,M1=fit(P[-1],T1); K0=tones(straight(T0),straight(warp(pre(P[0]),M0,(W,H)))); K1=tones(straight(T1),straight(warp(pre(P[-1]),M1,(W,H))))
        last=n-1
        if s==0: # the frame in which he has come as far as in the last one, on his way there
            f=[np.abs(gray(warp(pre(P[i]),M1,(W,H)))-gray(warp(pre(P[-1]),M1,(W,H)))).mean() for i in range(8,50)]; last=8+int(np.argmin(f))
        u=way(P[:last+1]); u=u/u[-1]; pick=[int(np.argmin(np.abs(u-j/EACH))) for j in range(EACH+1)]; told.append((film,k,round(float(c0),3),round(float(c1),3),last,pick))
        for j,i in enumerate(pick):
            if s and j==0: continue
            v=u[i]; M=M0*(1-v)+M1*v; K=K0*(1-v)+K1*v; q=P[i]
            if s==0 and j==EACH: q=P[-1]; M=M1; K=K1 # this is the painting
            q=straight(warp(pre(q),M.astype(np.float32),(W,H))); D.append(np.dstack([(q[...,:3]@K[:,:3].T+K[:,3]).clip(0,255),np.where(q[...,3]<6,0,q[...,3])]).round().astype(np.uint8)); deg.append(45*(s+j/EACH))
    D=np.stack(D); al=D[...,3].max(0)>0; ys,xs=np.nonzero(al); x0,y0,x1,y1=xs.min()-8,ys.min()-8,xs.max()+9,ys.max()+9; D=D[:,y0:y1,x0:x1]; box=(x0-380,y0-700,x1-380,y1-700); J=np.zeros((len(D),34,2),np.float32); top=np.nonzero(D[0][...,3].max(1)>127)[0][0]
    for i,q in enumerate(D):
        r=np.nonzero((q[top:top+70,:,3]>127).any(0))[0]; J[i,33]=((r.min()+r.max())/2+box[0])/FX,(top+42+box[1])/FY
        for z,(a,b) in {23:(8,-200),24:(-8,-200),25:(12,-130),26:(-12,-130),27:(14,-50),28:(-14,-50),29:(14,-8),30:(-14,-8),31:(14,-8),32:(-14,-8)}.items(): J[i,z]=(a,b)
    np.savez_compressed('out/%ssuit_turn.npz'%p,box=np.int32(box),fb_D=D,fb_J=J,fb_deg=np.float32(deg)); print(p,D.shape,box,'%d s'%(time.time()-t0)); [print('  ',t) for t in told]; sys.stdout.flush()
if __name__=='__main__':
    for p in sys.argv[1:]: one(p)
