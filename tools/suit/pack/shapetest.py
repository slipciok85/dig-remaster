# the way his body is turned, by the old sampling and by the new one, over 40 drawings in a row: how much of it goes back and forth
import sys; sys.path.insert(0,'/home/claude/dig-page/tools/takes/lips')
import numpy as np,cv2
from takes import *
T=Takes('/dev/shm/t/takes_new.dat'); E=40; ROOM=144
def soft(a,r): k=2*r+1; return cv2.blur(cv2.blur(a,(k,k),borderType=cv2.BORDER_CONSTANT),(k,k),borderType=cv2.BORDER_CONSTANT)
def shape(cov,lum):
    cov=cov.astype(np.float32); lum=np.where(cov>200,lum,255).astype(np.float32); h,w=cov.shape; most=np.zeros((h,w),np.float32); P=np.pad(lum,3,constant_values=0); C=np.pad(cov,3)
    for dx,dy in ((3,0),(0,3),(2,2),(-2,2)):
        a=P[3-dy:3-dy+h,3-dx:3-dx+w]; b=P[3+dy:3+dy+h,3+dx:3+dx+w]; ok=(C[3-dy:3-dy+h,3-dx:3-dx+w]>=200)&(C[3+dy:3+dy+h,3+dx:3+dx+w]>=200); most=np.maximum(most,np.where(ok,np.minimum(a,b),0))
    most[lum>=90]=0; line=np.where(most>0,np.clip((most*.78-lum)*640/(most+12),0,255),0); l=cv2.dilate(line.astype(np.float32),np.ones((3,3),np.uint8)); flat=np.pad(cov*(255-l)/255,8); nx=np.zeros_like(flat); ny=np.zeros_like(flat); s=flat
    for r,much in ((2,1.5),(3,3.2),(7,6.6)):
        s=soft(s,r); nx[:,2:-2]+=(s[:,:-4]-s[:,4:])*much/255/4; ny[2:-2]+=(s[:-4]-s[4:])*much/255/4
    return nx,ny
def old(c,a):
    h,w=a.shape; k=min(.5,ROOM/max(w,h)); e=1/k; ch,cw=int(np.ceil(h*k)),int(np.ceil(w*k)); Y=np.arange(ch); X=np.arange(cw); L=(c@np.float32((.3,.59,.11))); cov=0; dark=255
    for fy in (.25,.75):
        for fx in (.25,.75): yy=np.minimum(h-1,((Y+fy)*e).astype(int)); xx=np.minimum(w-1,((X+fx)*e).astype(int)); cov=cov+a[yy][:,xx].astype(np.float32)/4; dark=np.minimum(dark,L[yy][:,xx])
    return shape(cov,dark),k,0,0
K=[None]
def new(c,a,ax,ay):
    h,w=a.shape; k=min(.5,ROOM/max(w,h)); k=K[0] if K[0] and K[0]<=k and K[0]>.7*k else k*.95; K[0]=k; e=1/k; ix,iy=int(np.floor(ax*k+.5)),int(np.floor(ay*k+.5)); ox,oy=ax-ix*e,ay-iy*e; ch,cw=int(np.ceil((h-oy)*k)),int(np.ceil((w-ox)*k)); L=(c@np.float32((.3,.59,.11))); ys=np.clip(np.floor(oy+np.arange(ch+1)*e+.5),0,h).astype(int); xs=np.clip(np.floor(ox+np.arange(cw+1)*e+.5),0,w).astype(int); cov=np.zeros((ch,cw),np.float32); lum=np.full((ch,cw),255,np.float32)
    for y in range(ch):
        for x in range(cw):
            z=L[ys[y]:ys[y+1],xs[x]:xs[x+1]].ravel()
            if z.size: m=min(4,max(1,z.size//4)); lum[y,x]=np.partition(z,m-1)[:m].mean(); cov[y,x]=a[ys[y]:ys[y+1],xs[x]:xs[x+1]].mean()
    return shape(cov,lum),k,ox,oy
for i in map(int,sys.argv[1:]):
    t=T.T[i]; C,A=T.draw(t,24,64); R={'old':[],'new':[],'new soft':[]}; prev=None; K[0]=None
    for c,a in zip(C,A):
        ys,xs=np.nonzero(a>8); x0,x1,y0,y1=xs.min(),xs.max()+1,ys.min(),ys.max()+1; c_,a_=(c*(a[...,None]/255.)).astype(np.float32)[y0:y1,x0:x1],a[y0:y1,x0:x1]; ax,ay=-t['x0']-x0,-t['y0']-y0
        for name,f in (('old',lambda:old(c_,a_)),('new',lambda:new(c_,a_,ax,ay))):
            (nx,ny),k,ox,oy=f(); M=np.float32([[1/k,0,x0+ox-8/k+.5/k],[0,1/k,y0+oy-8/k+.5/k]]); q=np.dstack([nx,ny]); l=np.sqrt((q**2).sum(2,keepdims=True)); q=q*np.where(l>.001,.96*np.tanh(l)/np.maximum(l,1e-4),1); R[name].append(cv2.warpAffine(q,M,(t['w'],t['h']),flags=cv2.INTER_LINEAR))
        n=R['new'][-1]; prev=n if prev is None else prev+(n-prev)*.42; R['new soft'].append(prev)
    m=cv2.erode((A.min(0)>250).astype(np.uint8),np.ones((9,9),np.uint8))>0; print(i,{k:('%.4f'%np.abs(np.diff(np.stack(v),2,axis=0))[:,m].mean(),'%.3f'%np.percentile(np.abs(np.diff(np.stack(v),2,axis=0))[:,m],99)) for k,v in R.items()})
    V=[cv2.resize(((np.stack(v)[20][...,0]*.5+.5)*255).clip(0,255).astype(np.uint8),None,fx=.8,fy=.8) for v in R.values()]; cv2.imwrite('/dev/shm/t/sh_%d.png'%i,np.hstack(V))
