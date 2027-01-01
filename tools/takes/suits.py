"""the space suits: python3 suits.py -> out/<person>s_<sight>.npz with the takes 'float' (he pushes the sticks, his legs follow) and 'does' (what he does with himself)"""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2,time
import mid; _o=mid.between; mid.between=lambda J,threads=1,less=1:_o(J,threads,less)
from key import *
from canon import pre,straight,warp,FX,FY,distinct,colours,look,pairs
from loops import hold
from make import Suits
S=Suits(new=True)
SIGHTS=('front','slant','side','back','behind'); ART={'low':(0,1,8,9,2),'maggie':(10,11,17,13,12),'brink':(18,19,25,21,20)}; FILM={'low':'suit_low','maggie':'suit_mag','brink':'suit_brink'}
PLACE={0:(-16,-62),1:(-20,-61),2:(-18,-62),8:None,9:None,10:(-17,-62),11:(-20,-61),12:(-18,-62),17:None,13:(-20,-61.5),18:(-17,-62),19:(-20,-61),20:(-18,-62),21:(-20,-61.5),25:None}
for q in S.P:
    for a in q['parts']:
        if a[0] in PLACE and PLACE[a[0]] is None: PLACE[a[0]]=a[1:3]
def nocross(q):
    "no red cross on his arm: that belongs to somebody else"
    a=q[...,3]>200; r,g,b=[q[...,k].astype(int) for k in range(3)]; m=((r>120)&(g<95)&(b<95)&(r>1.7*g)&a).astype(np.uint8); h,w=m.shape; n,l,st,ce=cv2.connectedComponentsWithStats(m,connectivity=8); ys=np.nonzero(a.any(1))[0]; top,hi=ys[0],ys[-1]-ys[0]; out=np.zeros_like(m)
    for k in range(1,n):
        y=(ce[k,1]-top)/hi
        if .20<y<.36 and st[k,4]>45 and st[k,2]<48 and st[k,3]<48: out[l==k]=1
    if out.any():
        # the one with a white arm around it, not the lamps of the box on his chest
        n,l,st,ce=cv2.connectedComponentsWithStats(out,connectivity=8); keep=np.zeros_like(out)
        for k in range(1,n):
            c=(l==k).astype(np.uint8); ring=(cv2.dilate(c,np.ones((13,13),np.uint8))>0)&(cv2.dilate(c,np.ones((7,7),np.uint8))==0)&a
            if st[k,4]>90 and ring.any() and np.median(q[...,:3][ring].min(1))>120: keep|=c
        if keep.any():
            big=cv2.dilate(keep,np.ones((25,25),np.uint8))>0; L=q[...,:3].astype(int).min(2); li=q[...,:3][big&a&(L>165)]; near=cv2.dilate(keep,np.ones((5,5),np.uint8))>0; pink=near&(r-np.minimum(g,b)>14)&a
            if len(li)>30: q=q.copy(); q[pink|(keep>0)]=np.r_[np.median(li,0),255].astype(np.uint8); z=(near&a&~(L<60)); q[...,:3][z]=cv2.medianBlur(q[...,:3],5)[z]
    return q
def one(p):
    t0=time.time(); F=frames('/home/claude/work/drawn/eleven/%s.mp4'%FILM[p]); C=np.stack([np.round(cut(f)).astype(np.uint8) for f in F]); n,h,w=C.shape[:3]; cw=w/5
    for k,s in enumerate(SIGHTS):
        own=[]
        for i in range(n):
            q,l,st,ce=cv2.connectedComponentsWithStats((C[i,...,3]>0).astype(np.uint8),connectivity=8); m=np.zeros((h,w),bool)
            for j in range(1,q):
                if int(ce[j,0]//cw)==k: m|=l==j
            d=C[i]*m[...,None]; x0=max(0,int(k*cw-40)); x1=min(w,int((k+1)*cw+40)); own.append(d[:,x0:x1])
        P=np.stack([nocross(d) for d in own]); a=S.art(ART[p][k],0).astype(np.float32); px,py=PLACE[ART[p][k]]; T=np.dstack([np.where(a[...,3:]>0,a[...,:3]/np.maximum(a[...,3:]/255,1e-3),0).clip(0,255),a[...,3]])
        # the painting of the game: its outline gives size and place
        ys,xs=np.nonzero(a[...,3]>127); A=(xs.min(),ys.min(),xs.max()+1,ys.max()+1); ys,xs=np.nonzero(P[0,...,3]>127); B=(xs.min(),ys.min(),xs.max()+1,ys.max()+1); sy=(A[3]-A[1])/(B[3]-B[1]); sx=(A[2]-A[0])/(B[2]-B[0]); 
        W,H=760,800; R=np.float32((380,700)); MT=np.float32([[FX,0,R[0]+px*8*FX],[0,FY,R[1]+py*8*FY]]); TT=warp(pre(T),MT,(W,H)); M=np.float32([[sx*FX,0,R[0]+(px*8+A[0]-B[0]*sx)*FX],[0,sy*FY,R[1]+(py*8+A[1]-B[1]*sy)*FY]]); g=lambda q:cv2.GaussianBlur((q[...,:3]@np.float32((.3,.5,.2))+(255-q[...,3])*.45)/255,(0,0),2.0).astype(np.float32); one_=warp(pre(P[0]),M,(W,H)); mm=cv2.dilate((TT[...,3]>10).astype(np.uint8),np.ones((15,15),np.uint8))*255
        try: cc,Q=cv2.findTransformECC(g(TT),g(one_),np.eye(2,3,dtype=np.float32),cv2.MOTION_AFFINE,(3,200,1e-6),mm,3)
        except cv2.error: cc,Q=0,np.eye(2,3,dtype=np.float32)
        I_=cv2.invertAffineTransform(Q); I_[0,1]=I_[1,0]=0; M=(np.vstack([I_,[0,0,1]])@np.vstack([M,[0,0,1]]))[:2].astype(np.float32); two=warp(pre(P[0]),M,(W,H)); K,b0,b1=colours(straight(TT),straight(two)); I=distinct(P); D=[]
        for i in I: q=straight(warp(pre(P[i]),M,(W,H))); D.append(np.dstack([(q[...,:3]@K[:,:3].T+K[:,3]).clip(0,255),np.where(q[...,3]<6,0,q[...,3])]).round().astype(np.uint8))
        al=np.max([d[...,3] for d in D],0)>0; ys,xs=np.nonzero(al); x0,y0,x1,y1=xs.min()-8,ys.min()-8,xs.max()+9,ys.max()+9; D=[d[y0:y1,x0:x1] for d in D]; box=(x0-380,y0-700,x1-380,y1-700); t=np.array(I,float); TM=np.arange(0,n-1,2/3); J=[];how=[]
        for u in TM:
            j=int(np.clip(np.searchsorted(t,u,'right')-1,0,len(t)-1)); e=min(j+1,len(t)-1); f=0 if e==j else (u-t[j])/(t[e]-t[j])
            if f<.07: how.append((j,None))
            elif f>.93: how.append((e,None))
            else: how.append((None,len(J))); J.append((D[j],D[e],float(f)))
        G=mid.between(J,1); sc=list(mid.score); out=[D[j] if g_ is None else G[g_] for j,g_ in how]; bad=[0. if g_ is None else sc[g_] for j,g_ in how]; out=hold(out,bad,2200); held=hold.count; m=8
        x=np.arange(1,m+1)/m; x=x*x*(3-2*x); L=[(out[-m+j],out[0],float(x[j])) for j in range(m-1)]; Z=mid.between(L,1); out[-m:]=Z+[out[0]]
        # the head: middle of the helmet
        top=np.nonzero(out[0][...,3].max(1)>127)[0][0]; J_=np.zeros((len(out),34,2),np.float32)
        for i,q in enumerate(out):
            r=np.nonzero((q[top:top+70,:,3]>127).any(0))[0]; J_[i,:,1]=0; J_[i,33]=((r.min()+r.max())/2+box[0] if len(r) else 0)/FX,(top+42+box[1])/FY
            for z,(u,v) in {23:(8,-200),24:(-8,-200),25:(12,-130),26:(-12,-130),27:(14,-50),28:(-14,-50),29:(14,-8),30:(-14,-8),31:(14,-8),32:(-14,-8)}.items(): J_[i,z]=(u,v)
        cutat=int(62*1.5); np.savez_compressed('out/%ssuit_%s.npz'%(p,s),box=np.int32(box),steer_D=np.stack(out[:cutat]),steer_J=J_[:cutat],does_D=np.stack(out[cutat:]),does_J=J_[cutat:]); print('%s %s: fits %.3f, %d drawings of %d, held %d, colours %.1f -> %.1f, box %s  %d s'%(p,s,cc,len(D),n,held,b0,b1,box,time.time()-t0),flush=True)
        c0=lambda q:(q[...,:3]*(1 if q.max()>1 else 1)+np.float32((150,120,100))*(1-q[...,3:]/255)).clip(0,255).astype(np.uint8)[...,::-1]; cv2.imwrite('/tmp/ss_%s_%s.png'%(p,s),np.hstack([c0(TT)[100:720,190:570]]+[c0(np.dstack([d[...,:3].astype(np.float32)*(d[...,3:]/255.),d[...,3].astype(np.float32)])) if False else cv2.copyMakeBorder(c0(np.dstack([d[...,:3].astype(np.float32)*(d[...,3:]/255.),d[...,3].astype(np.float32)])),0,max(0,620-d.shape[0]),0,0,cv2.BORDER_CONSTANT)[:620] for d in (out[0],out[30],out[60],out[120],out[-1])]))
if __name__=='__main__':
    for p in sys.argv[1:]: one(p)
