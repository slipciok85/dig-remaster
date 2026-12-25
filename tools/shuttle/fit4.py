# where the joints are in every picture of the arm (own drawing is put there afterwards)
import numpy as np,cv2,pickle,sys
from scipy.optimize import minimize
import cels; from frames import roompal; from back2 import back
P=roompal(2).astype(int); R=cels.load('arm_cels.bin'); Z=2.0; ZY=2.4; W,H=int(330*Z),int(140*ZY)
def clean(c,i,b):
    x,y,px,on=R[c][i]; m=np.zeros((200,448),bool); col=np.zeros((200,448,3),int); y0,x0=max(y,0),max(x,0); y1,x1=min(200,y+px.shape[0]),min(448,x+px.shape[1]); q=np.s_[y0-y:y1-y,x0-x:x1-x]
    bb=P[b.clip(0,255)][y0:y1,x0:x1]; f=P[px[q]]; d=np.abs(f-bb).max(2); m[y0:y1,x0:x1]=on[q]&(d>10); col[y0:y1,x0:x1]=f; return m,col
def big(m): return cv2.GaussianBlur(cv2.resize(m[:140,:330].astype(np.float32),(W,H),interpolation=cv2.INTER_AREA if 0 else cv2.INTER_LINEAR),(0,0),1.5)
def tube(im,p,q,r0,r1):
    p,q=np.array(p),np.array(q); d=q-p; L=np.hypot(*d)+1e-6; n=np.array([-d[1],d[0]])/L; cv2.fillPoly(im,[np.int32(np.array([p+n*r0,q+n*r1,q-n*r1,p-n*r0])*16)],1.,cv2.LINE_AA,4); cv2.circle(im,tuple(np.int32(q*16)),int(r1*16),1.,-1,cv2.LINE_AA,4)
S=np.array([257.,132.]); FW,SD=14,5
u=lambda p:np.array([(p[0]+.5)*Z,(p[1]+.5)*ZY])
def arm(v,im):
    tube(im,u(S),u(v[0:2]),7.4,6.4); tube(im,u(v[0:2]),u(v[2:4]),6.6,5.2)
cover=None
def gold(c,i):
    x,y,px,on=R[c][i]; f=P[px]; g=on&(f[...,0]>130)&(f[...,0]-f[...,2]>70)&(f[...,1]-f[...,2]>35)&(f[...,0]-f[...,1]<90); ys,xs=np.where(g); k=xs<xs.min()+9 if len(xs) else None
    return None if len(xs)<3 else np.array([x+xs[k].mean(),y+ys[k].mean()])
def cost(v,g,w,G=None):
    im=np.zeros((H,W),np.float32); arm(v,im); im=cv2.GaussianBlur(im,(0,0),1.5); e=float((np.abs(im-g)*w).sum())
    if G is not None: q=(G-v[2:4]); q=q/(np.hypot(*q)+1e-6); p=np.array([-q[1],q[0]]); d=v[:2]-(G+q*FW+p*SD); e+=14*float(np.hypot(*d))**1.5
    return e
if __name__=='__main__':
    b=back(True); out=[]; n=len(R[4]); prev=None
    order=list(range(n)); T=[]
    for i in order[1:]:
        m,col=clean(4,i,b); lab,k=None,None
        nn,l,st,ce=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8); keep=np.zeros_like(m)
        for q in range(1,nn):
            x,y,w,h,a=st[q]
            if a>12 and x+w>150 : keep|=l==q
        g=big(keep); weight=np.ones_like(g); weight[int(118*ZY):]=0
        cand=[prev] if prev is not None else [np.array([205.,88,163,60])]
        best=None; G=gold(4,i)
        for c0 in cand+([cand[0]+[0,4,0,4],cand[0]-[4,4,4,4]] ):
            r=minimize(cost,c0,args=(g,weight,G),method='Powell',options=dict(xtol=.05,ftol=1e-4,maxiter=12))
            if best is None or r.fun<best.fun: best=r
        prev=best.x; out.append((i,best.x,best.fun))
        if i%6==1:
            im=cv2.resize((P[b.clip(0,255)][:140,:330]*.4+col[:140,:330]*m[:140,:330,None]*.6).astype(np.uint8),(W,H)).copy(); pts=[np.int32(u(p)) for p in (S,prev[:2],prev[2:])]; cv2.polylines(im,[np.array(pts)],False,(0,255,0),1,cv2.LINE_AA); G is not None and cv2.circle(im,tuple(np.int32(u(G))),4,(255,0,0),1); cv2.circle(im,tuple(np.int32(u(prev[:2]))),4,(255,255,0),1); cv2.putText(im,f'{i} {best.fun:.0f}',(5,14),0,.45,(255,255,0),1); T.append(im[:,120:])
    pickle.dump(out,open('fit4.pkl','wb')); print([(i,np.round(v).astype(int).tolist(),int(f)) for i,v,f in out][::4])
    while len(T)%5: T.append(T[0]*0)
    cv2.imwrite('/tmp/v.png',np.vstack([np.hstack(T[k:k+5]) for k in range(0,len(T),5)])[...,::-1])
