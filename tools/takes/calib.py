"where a foot really is while it stands: follows the lower edge of the boot from drawing to drawing"
import sys; sys.path.insert(0,'/home/claude/work/drawn')
import numpy as np,cv2
from scipy.ndimage import gaussian_filter1d as gf
def pic(q): a=q[...,3:].astype(np.float32)/255; return q[...,:3].astype(np.float32)*a+128*(1-a)
def shift(A,B,x,y,w=44,up=17,dn=5,far=11):
    "B's boot at (x, y), where was it in A -> dx, dy from A to B, and how sure"
    H,W=A.shape[:2]; x0,x1,y0,y1=int(x)-w,int(x)+w,int(y)-up,int(y)+dn
    P=lambda I,a,b,c,d:cv2.copyMakeBorder(I[max(0,b):min(H,d),max(0,a):min(W,c)],max(0,-b),max(0,d-H),max(0,-a),max(0,c-W),cv2.BORDER_CONSTANT,value=(128,128,128))
    b=P(B,x0,y0,x1,y1); a=P(A,x0-far,y0-5,x1+far,y1+5); m=cv2.matchTemplate(a,b,cv2.TM_SQDIFF)/b.size; _,_,_,_=0,0,0,0; k=np.unravel_index(m.argmin(),m.shape); sx=sy=0.
    if 0<k[1]<m.shape[1]-1: p,q,r=m[k[0],k[1]-1:k[1]+2]; sx=(p-r)/(2*(p-2*q+r)+1e-6)
    if 0<k[0]<m.shape[0]-1: p,q,r=m[k[0]-1:k[0]+2,k[1]]; sy=(p-r)/(2*(p-2*q+r)+1e-6)
    edge=k[1] in(0,m.shape[1]-1) or k[0] in(0,m.shape[0]-1); return far-(k[1]+sx),5-(k[0]+sy),0. if edge else 1/(1+m.min()/60)
def follow(D,S,box,on,k,fx=1.10,fy=1.15):
    """D n drawings of a cycle, S n x 2 where the tracker has the sole (pixels of the paintings), on: from when to when it stands, k: the foot (it comes down at k/2) -> S again, better in between"""
    n=len(D); a,b=int(np.floor(on[0]*n)),int(np.ceil(on[1]*n)); I=[(i+k*n//2)%n for i in range(a,b+1)]; G=[pic(D[i]) for i in I]; X=np.array([S[i] for i in I]); px=np.c_[X[:,0]*fx-box[0],X[:,1]*fy-box[1]]; rows=[];rhs=[[],[]];w=[]
    for d in (1,2,4):
        for j in range(d,len(I)):
            far=11+int(8*(d-1)*(1 if n>=60 else 2.2)); dx,dy,c=shift(G[j-d],G[j],px[j,0],px[j,1],far=far if n>=60 else far+10); g=px[j]-px[j-d]
            if abs(dx-g[0])>9+3*d or abs(dy-g[1])>7: c*=.05 # it cannot be that wrong
            r=np.zeros(len(I)); r[j]=1; r[j-d]=-1; rows.append(r*c); rhs[0].append(dx*c); rhs[1].append(dy*c); w.append(c)
    for i in range(len(I)): r=np.zeros(len(I)); r[i]=.03; rows.append(r); rhs[0].append(px[i,0]*.03); rhs[1].append(px[i,1]*.03)
    for i in range(1,len(I)-1): r=np.zeros(len(I)); r[i-1:i+2]=(.35,-.7,.35); rows.append(r); rhs[0].append(0); rhs[1].append(0)
    A=np.array(rows); q=np.stack([np.linalg.lstsq(A,np.array(v),rcond=None)[0] for v in rhs],1); q=np.c_[(q[:,0]+box[0])/fx,(q[:,1]+box[1])/fy]; return I,q,np.array(w)
def fit(x,*Y,deg=4):
    "one smooth way through several measurements, whichever of them is wrong now and then"
    x=np.asarray(x,float); u=2*(x-x.min())/(np.ptp(x)+1e-9)-1; A=np.vander(np.concatenate([u]*len(Y)),deg+1); y=np.concatenate(Y); w=np.ones(len(y))
    for _ in range(12): c=np.linalg.lstsq(A*w[:,None],y*w,rcond=None)[0]; r=np.abs(A@c-y); w=1/np.sqrt(1+(r/2.5)**2)
    return np.vander(u,deg+1)@c
def better(D,S,box,on):
    "S n x 2 x 2 -> corrected; what lies between goes over smoothly"
    n=len(D); O=S.copy(); worst=[]
    for k in (0,1):
        I,q,w=follow(D,S[:,k],box,on,k); t=S[I,k]; j=np.arange(len(I)); q=np.stack([fit(j,t[:,c],q[:,c]) for c in (0,1)],1); e=np.full((n,2),np.nan); e[I]=q-S[I,k]; worst.append(np.abs(e[I]).max(0)); L=n-len(I); a,b=e[I[-1]],e[I[0]]
        for j in range(1,L+1):
            u=j/(L+1); u=u*u*(3-2*u); e[(I[-1]+j)%n]=a*(1-u)+b*u
        O[:,k]=S[:,k]+np.stack([gf(e[:,c],1.0,mode='wrap') for c in (0,1)],1)
    return O,worst
def soles_of(name):
    "of the walk and the run of one of out/*.npz, better ones"
    import os
    from pack import soles
    f='/home/claude/work/drawn/av1/%s.sole.npz'%name
    if os.path.exists(f): return np.load(f)
    z=np.load('/home/claude/work/drawn/out/%s.npz'%name); W=z['walk_J']; F=[W[15,31,:2]-W[15,29,:2],W[45,32,:2]-W[45,30,:2]]; r={}
    g='/home/claude/work/drawn/out/runs/%s.npz'%name; g=np.load(g) if os.path.exists(g) else None
    for t,on in (('walk',(0,.62)),('run',(.03,.31))): D,J=(g['D'],g['J']) if t=='run' and g is not None else (z[t+'_D'],z[t+'_J']); S=soles(J,F,(0,0))[:,34:36]; r[t],w=better(D,S,z['box'],on); print(name,t,'moved by at most',np.round(w,1).tolist(),flush=True)
    np.savez(f,**r); return r
if __name__=='__main__':
    from pack import soles
    for a in sys.argv[1:]:
        z=np.load('out/%s.npz'%a); 
        for t,on in (('walk',(0,.62)),('run',(.03,.31))):
            D=z[t+'_D']; J=z[t+'_J']; W=z['walk_J']; F=[W[15,31,:2]-W[15,29,:2],W[45,32,:2]-W[45,30,:2]]; S=soles(J,F,(0,0))[:,34:36]; O,w=better(D,S,z['box'],on); n=len(D)
            for k in (0,1): I=[(i+k*n//2)%n for i in range(int(on[0]*n),int(on[1]*n)+1,3 if n>=60 else 1)]; print(a,t,'LR'[k],'tracker x',np.round(S[I,k,0]).astype(int),'\n      follows   ',np.round(O[I,k,0]).astype(int),' y',np.round(S[I,k,1]).astype(int),np.round(O[I,k,1]).astype(int))
