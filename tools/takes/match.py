"""which drawing of the films is the nearest one to each painting: python3 match.py low|brink|maggie -> match/<person>.pkl
for every painting the best drawings: (distance, clip, number, mirrored, dx, dy): the ground point of the drawing lies dx, dy pixels of the drawings right of and below the corner of the painting"""
import sys,glob,os,pickle,time; sys.path[:0]=['/home/claude/work/drawn']
import numpy as np,cv2
from oldarts import cells,CELL,N
D='/home/claude/work/drawn/'; W=np.float32([1,1,1,1.4])
def clips(person,new=True):
    "name -> drawings, box: the films of the actions, and how he stands from every side"
    R={}
    short={'low':'low','brink':'brink','maggie':'mag'}[person]
    for f in sorted(glob.glob(D+'out/act_%s_*.npz'%short)): R[os.path.basename(f)[:-4]]=(f,'D')
    for s in ('front','slant','side','back','behind'):
        for k in ('idle','walk','run')+(('talk',) if s in ('front','slant','side') else ()): R['%s_%s'%(k,s)]=(D+'out/%s_%s.npz'%(person,s),k+'_D')
    R['turn']=(D+'out/%s_turn.npz'%person,'fb_D'); return R
def feats(name,src,person):
    "cells of every drawing, and its box; cached"
    p=D+'match/f_%s_%s.npz'%(person,name); f,k=src
    if os.path.exists(p) and os.path.getmtime(p)>os.path.getmtime(f): z=np.load(p); return z['F'],z['box'],z['I']
    z=np.load(f); Dr=z[k]; I=np.arange(0,len(Dr),{'idle':12,'talk':3,'walk':3,'run':3,'turn':3}.get(name.split('_')[0],1)); F=np.stack([cells(np.dstack([(q[...,:3].astype(np.float32)*(q[...,3:]/255.)),q[...,3]]).astype(np.uint8),1,1) for q in Dr[I]]).astype(np.float16); W_=Dr.shape[2]; np.savez(p,F=F,box=z['box'],I=I); return F,z['box'],I
def half(F): return F.reshape(len(F),N//2,2,N//2,2,4).mean((2,4))
def run(person,only=None):
    "a quick look at everything, half as fine, then the best of them once more"
    from review import rows_of
    rows,I=rows_of(person); O=np.load(D+'match/old.npz')['F'].astype(np.float32); C=clips(person); names=[k for k in C if not only or k in only]; Z=[feats(k,C[k],person) for k in names]; idx=[(a,q,int(n)) for a,k in enumerate(names) for q,n in enumerate(Z[a][2])]; F=np.concatenate([z[0] for z in Z]).astype(np.float32); W2=np.sqrt(W)[None,None,None]; n=N//2; t0=time.time(); H=half(F)*W2; Fe=(H*H).sum((1,2,3)); S=[np.fft.rfft2(x,axes=(1,2)).astype(np.complex64) for x in (H,H[:,:,::-1])]; best={}; Fw=F*W2; Fi=(Fw*Fw).sum((1,2,3))
    for i in I:
        o=half(O[i:i+1])*W2; oe=float((o*o).sum()); o=np.conj(np.fft.rfft2(o,axes=(1,2)).astype(np.complex64)); L=[]
        for m,s in enumerate(S):
            for k in range(0,len(s),512):
                c=np.fft.irfft2((s[k:k+512]*o).sum(3),s=(n,n),axes=(1,2)).reshape(-1,n*n); a=c.argmax(1); L.append(np.c_[1-2*c[np.arange(len(c)),a]/(Fe[k:k+512]+oe),np.arange(k,k+len(c)),np.full(len(c),m),a//n,a%n])
        L=np.concatenate(L); L=L[L[:,0].argsort()][:70]; R=[]; q=O[i]*W2[0]; qe=float((q*q).sum()); q=np.conj(np.fft.rfft2(q,axes=(0,1)))
        for d,j,m,_,_ in L:
            j,m=int(j),int(m); f=Fw[j][:,::-1] if m else Fw[j]; c=np.fft.irfft2((np.fft.rfft2(f,axes=(0,1))*q).sum(2),s=(N,N)); a=int(c.argmax()); sy,sx=a//N,a%N; d=1-2*c[sy,sx]/(Fi[j]+qe)
            # between the cells
            def top(l,z,r): e=l-2*z+r; return 0. if abs(e)<1e-9 else float(np.clip(.5*(l-r)/e,-.5,.5))
            fx=top(c[sy,(sx-1)%N],c[sy,sx],c[sy,(sx+1)%N]); fy=top(c[(sy-1)%N,sx],c[sy,sx],c[(sy+1)%N,sx]); a,_,num=idx[j]; sy=sy-N if sy>N/2 else sy; sx=sx-N if sx>N/2 else sx; box=Z[a][1]; gx,gy=-box[0],-box[1]; gx=N*CELL-gx if m else gx; R.append((float(d),names[a],num,m,float(gx-(sx+fx)*CELL),float(gy-(sy+fy)*CELL)))
        best[i]=sorted(R)
    pickle.dump(best,open(D+'match/%s.pkl'%person,'wb')); print(person,len(I),'paintings',len(idx),'drawings','%d s'%(time.time()-t0))
if __name__=='__main__':
    for p in sys.argv[1:]: run(p)
