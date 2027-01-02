# Low from behind with the claw (film 412): new helmet and pack over him, where the old pack was; no cross on his sleeve
from back60 import *
import gc
SH=60
def wide(q,M): # from the canvas of the sheet to a wider one
    N=np.array(M,float).copy(); N[0,2]+=SH; return cv2.warpAffine(q,N,(W+SH,H),flags=cv2.INTER_CUBIC if q.ndim==3 else cv2.INTER_LINEAR)
def load(a,b):
    t=s.T[412]; C,A=s.draw(t,a,b); R=[]
    for c,al in zip(C,A): o=np.zeros((H,W+SH,4),np.float32); x=300+SH+t['x0']; y=620+t['y0']; h,w=al.shape; h=min(h,H-y); w=min(w,W+SH-x); o[y:y+h,x:x+w]=prem(c[:h,:w],al[:h,:w]); R.append(o)
    return R
def grey_(q): return cv2.GaussianBlur((q[...,:3]@np.float32((.3,.5,.2))+110*(1-q[...,3]/255)).astype(np.float32),(0,0),1.2)
def track():
    t=s.find(3,0,4)[0]; C,A=s.draw(t,0,1); q=place(C[0],A[0],t); ref=grey_(prem(q[...,:3],q[...,3])); x0,y0,x1,y1=186,124,410,398; T=ref[y0:y1,x0:x1]; M=np.float32([[1,0,x0+SH],[0,1,y0]]); R=[]; cc=[]
    for a in range(0,217,24):
        for o in load(a,min(217,a+24)):
            try: c,N=cv2.findTransformECC(T,grey_(o),M.copy(),cv2.MOTION_EUCLIDEAN,(3,80,1e-5),None,1); M=N
            except cv2.error: c=0
            A_=np.vstack([M,[0,0,1]])@np.array([[1,0,-x0],[0,1,-y0],[0,0,1.]]); A_[0,2]-=SH; R.append(A_[:2].copy()); cc.append(c)
    return np.array(R),np.array(cc)
def parts():
    O,spr,off,M=film(3,4); del O; gc.collect(); return spr,off,M[0]
def nored(q,inside):
    "red spots under this mask are filled from around"
    a=np.maximum(q[...,3:]/255,1e-3); c=q[...,:3]/a; m=((c[...,0]-c[...,1]>26)&(c[...,0]-c[...,2]>14)&(q[...,3]>120)&(inside>.5)).astype(np.uint8)
    n_,l_,st_,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)),connectivity=8); m[:]=0; lu=c.mean(2)
    for k in range(1,n_): # only what lies on white cloth
        if st_[k,4]<5: continue
        b=(l_==k).astype(np.uint8); r=(cv2.dilate(b,np.ones((13,13),np.uint8))>0)&(cv2.dilate(b,np.ones((7,7),np.uint8))==0)&(q[...,3]>250)
        if r.sum()>8 and np.percentile(lu[r],75)>205: m|=b
    if m.sum()<3: return q
    m=cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))); ys,xs=np.nonzero(m); y0,y1,x0,x1=max(0,ys.min()-16),ys.max()+17,max(0,xs.min()-16),xs.max()+17; z=c[y0:y1,x0:x1]; mk=m[y0:y1,x0:x1]; al=q[y0:y1,x0:x1,3]; lum=z.mean(2); ok=((mk==0)&(al>250)&(lum>185)).astype(np.float32); d=cv2.distanceTransform((al>110).astype(np.uint8),cv2.DIST_L2,5)
    f=cv2.GaussianBlur(z*ok[...,None],(0,0),5)/np.maximum(cv2.GaussianBlur(ok,(0,0),5),1e-4)[...,None]; line=np.clip((3.0-d)/1.3,0,1)[...,None]; f=f*(1-line)+np.float32((34,31,34))*line; o=q.copy(); w=cv2.GaussianBlur(mk.astype(np.float32),(0,0),.7)[...,None]; o[y0:y1,x0:x1,:3]=(z*(1-w)+f*w)*a[y0:y1,x0:x1]; return o
def one(o,spr,off,M0,A):
    N=(np.vstack([A,[0,0,1]])@np.vstack([M0,[0,0,1]]))[:2]; k=wide(off,N).clip(0,1); o=o*(1-k)[...,None]; left=wide(LEFT,N); o=nored(o,left); return over(o,wide(spr,N).clip(0,255))
X_L,Y_L=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32)); LEFT=((X_L<188)&(Y_L>120)&(Y_L<330)|(X_L>410)&(Y_L>120)&(Y_L<300)).astype(np.float32)
OFF=lambda off:off*((X_L>186)&(X_L<436))
if __name__=='__main__':
    R,cc=track(); pickle.dump((R,cc),open(W_+'claw.pkl','wb')); print('cc',cc.min().round(3),cc.mean().round(3)); ang=np.degrees(np.arctan2(R[:,1,0],R[:,0,0])); print('angles',ang[::18].round(1)); print('middle',[(R[i]@np.array([298,260,1])).round(1).tolist() for i in range(0,217,24)])
    spr,off,M0=parts(); off=OFF(off); L=[]
    for a in range(0,217,24):
        for i,o in zip(range(a,217),load(a,min(217,a+24))):
            if i in (0,30,36,39,40,44,90,100,120,150,180,205,216): q=one(o,spr,off,M0,R[i]); L.append((q[...,:3]+BG*(1-q[...,3:]/255)).clip(0,255).astype(np.uint8)[30:420,30:500,::-1].copy()); cv2.putText(L[-1],str(i),(6,24),0,.8,(0,255,255),2)
    L.append(L[0]*0); cv2.imwrite('/dev/shm/t/claw.jpg',cv2.resize(np.vstack([np.hstack(L[k:k+7]) for k in (0,7)]),None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA),[1,92])
