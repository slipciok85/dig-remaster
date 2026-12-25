# the same for the second animation: arm, link and vehicle
import numpy as np,cv2,pickle,sys
from scipy.optimize import minimize
import fit4; from fit4 import *
b=back(True).copy(); fit4_b=b
vb=(238,41,321,65) # the vehicle when it has been let go
def tube2(im,p,q,r0,r1): tube(im,u(p),u(q),r0,r1)
HEX=np.array([(.0,.95),(.02,.45),(.2,.35),(.35,.12),(.86,.0),(.98,.35),(1.,.62),(.93,1.),(.22,.93)])
KEY=[0,24,46,60]; WH=[(82,21),(86,22),(85,22),(82,23)]
def wh(i): return np.array([np.interp(i,KEY,[a[k] for a in WH]) for k in (0,1)])
def modelA(v,i,im):
    s=np.array([v[8],132.]); tube2(im,s,v[0:2],7.4,6.4); tube2(im,v[0:2],v[2:4],6.6,5.4); tube2(im,v[2:4],v[4:6],5.6,5.6)
    q=v[6:8]+HEX*wh(i); cv2.fillPoly(im,[np.int32(np.array([u(p) for p in q])*16)],1.,cv2.LINE_AA,4)
def modelB(v,im):
    s=np.array([v[2],132.]); tube2(im,s,v[0:2],7.4,6.4)
def modelC(v,im):
    s=np.array([v[4],132.]); tube2(im,s,v[0:2],7.4,6.4); tube2(im,v[0:2],v[2:4],6.6,5.2)
def run(f,c0,g,w,extra=lambda v:0,it=12):
    def cost(v):
        if not np.all(np.abs(v-c0)<26): return 1e7+float(np.nan_to_num(np.abs(v-c0),nan=1e9,posinf=1e9).clip(0,1e9).sum())
        im=np.zeros((H,W),np.float32); f(v,im); im=cv2.GaussianBlur(im,(0,0),1.5); return float((np.abs(im-g)*w).sum())+extra(v)
    r=minimize(cost,c0,method='Powell',options=dict(xtol=.05,ftol=1e-4,maxiter=it)); return r.x,r.fun
if __name__=='__main__':
    out=[]; T=[]; n=len(R[5]); W1=np.ones((H,W),np.float32); W1[int(118*ZY):]=0
    A=[np.array(a,float) for a in ((216.7,24.5,143,25,145,65,96,60,257),(264,5,213,3,211.5,42,163,34,257),(270,7,253.6,9,251,49,208,44,252),(267,6,279,4,277,41,238,42,248))]
    prev=None
    for i in range(n):
        m,col=clean(5,i,b); nn,l,st,ce=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8); keep=np.zeros_like(m)
        for q in range(1,nn):
            x,y,w,h,a=st[q]
            if a>12 and not (y>70 and h<30 and x<220 and i<40) and not (i>146 and x+w<150): keep|=l==q
        g=big(keep); w=W1.copy()
        if i<74:
            c0=np.array([np.interp(i,[0,24,46,62],[a[k] for a in A]) for k in range(9)]); cc=[c0]+([prev] if prev is not None else [])
            f=(lambda v,im,i=i:modelA(v,i,im)); ex=lambda v:8*np.abs(v-c0).clip(3,None).sum()+40*abs(v[8]-c0[8])+(200*(np.abs(v[6:8]-[238,42]).sum()) if i>=58 else 0); it=6
        else:
            if i<147:
                x0,y0=int(vb[0]*Z),int(vb[1]*ZY); w[int(38*ZY):int(68*ZY),:]=0
            w[:int(1*ZY)]=0
            if i<128: cc=[np.array([267,6,248.])] if i==74 else [prev[[0,1,-1]]]; f=modelB; ex=lambda v:60*abs(v[1]-(4 if i<120 else 7))+ (0); it=8
            else:
                if len(prev)!=5: prev=np.array([258.,8.,218,-14,prev[-1]])
                ys,xs=np.where(keep[:70,:236]); G=None; cc=[prev]
                if len(xs) and ys[xs.argmin()]>1: cc=[np.array([prev[0]-1.5,prev[1]+2,xs.min()+3,ys[xs.argmin()]+1.,prev[4]])]
                elif len(xs): cc.append(np.array([prev[0]-1.5,prev[1]+2,xs.min()-8,-6.,prev[4]])); f=modelC; it=12
                G=fit4.R and None
                x,y,px,on=R[5][i]; ff=P[px]; gg=on&(ff[...,0]>130)&(ff[...,0]-ff[...,2]>70)&(ff[...,1]-ff[...,2]>35)&(ff[...,0]-ff[...,1]<90); ys,xs=np.where(gg)
                if len(xs)>3: k=xs<xs.min()+9; G=np.array([x+xs[k].mean(),y+ys[k].mean()])
                def ex(v,G=G):
                    e=30*abs(v[4]-257)+60*max(0,abs(v[1]-np.interp(i,[124,134,144],[7,19,43]))-3)*(i<146)
                    if G is not None: q=G-v[2:4]; q=q/(np.hypot(*q)+1e-6); p=np.array([-q[1],q[0]]); e+=14*float(np.hypot(*(v[:2]-(G+q*14+p*5))))**1.5
                    return e
        best=min((run(f,c,g,w,ex,it) for c in cc),key=lambda r:r[1]); prev=best[0]; out.append((i,)+best)
        if i%6==0 or i in (76,130,150):
            im=cv2.resize((P[b.clip(0,255)][:140,:330]*.35+col[:140,:330]*m[:140,:330,None]*.65).astype(np.uint8),(W,H)).copy(); v=prev
            if len(v)==9: L=[(v[8],132),v[:2],v[2:4],v[4:6]]; q=v[6:8]+HEX*wh(i); cv2.polylines(im,[np.int32([u(p) for p in q])],True,(255,0,255),1,cv2.LINE_AA)
            elif len(v)==3: L=[(v[2],132),v[:2]]
            else: L=[(v[4],132),v[:2],v[2:4]]
            cv2.polylines(im,[np.int32([u(p) for p in L])],False,(0,255,0),1,cv2.LINE_AA); cv2.putText(im,f'{i} {best[1]:.0f}',(5,14),0,.45,(255,255,0),1); T.append(im[:,160:])
    pickle.dump(out,open('fit5.pkl','wb'))
    while len(T)%6: T.append(T[0]*0)
    cv2.imwrite('/tmp/v.png',np.vstack([np.hstack(T[k:k+6]) for k in range(0,len(T),6)])[...,::-1])
