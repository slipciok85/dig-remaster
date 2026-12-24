# People with a torch (costumes 68, 137, 138, 158) and Brink far away against the light (153-155). Fills EXTRA of lying.py:
# low 921-.. are taken; here low 931-936 walking towards us, 941-946 walking away (legs of a walk under the torch drawing), brink 951-953
import cv2,numpy as np
from lying import EXTRA
def join(top,leg,a=.62,b=.70,over=5): # the upper body with its arms from one drawing, the legs from the other
    H=min(top[0].shape[0],leg.shape[0]); W=max(top[0].shape[1],leg.shape[1])+24; out=[]
    def put(q): o=np.zeros((H,W,4),np.uint8); q=q[-H:]; A=q[...,3]>127; r=q[int(H*a):int(H*b)]; xs=np.where((r[...,3]>127)&(r[...,2]<70)&(r[...,0]>110))[1]; c=(xs.min()+xs.max()+1)/2; x=int(round(W/2-c)); x0=max(0,x); o[:,x0:x0+q.shape[1]-(x0-x)]=q[:,x0-x:][:,:W-x0]; return o
    L=put(leg).astype(np.float32); LO=(L[...,3]>127)&(L[...,0]>105)&(L[...,2]<62)&(L[...,0]>L[...,1]+45)
    n,l,st,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(LO.astype(np.uint8),cv2.MORPH_OPEN,np.ones((7,9)))); legs=cv2.dilate((l==1+st[1:,4].argmax()).astype(np.uint8),np.ones((9,5))).astype(bool); belt=None
    for t in top:
        T=put(t).astype(np.float32); O=(T[...,3]>127)&(T[...,0]>105)&(T[...,2]<62)&(T[...,0]>T[...,1]+45); mid=O[:,W//2-14:W//2+14].mean(1)
        if belt is None: belt=int(H*.3)+int(np.where(mid[int(H*.3):]>.6)[0][0])+over
        m=np.zeros((H,W),np.float32); m[:belt]=1
        arm=(T[...,3]>40)&~cv2.morphologyEx(O.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((7,7))).astype(bool); arm[int(H*.66):]=False; arm[:belt]=True
        n,l,st,_=cv2.connectedComponentsWithStats(arm.astype(np.uint8),connectivity=8); main=l[belt-8,W//2]; arm=l==main; low_=arm.copy(); low_[:belt]=False; low_=cv2.morphologyEx(low_.astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,7)))>0; arm[belt:]=low_[belt:]; arm[:,W//2-16:W//2+16]&=np.arange(H)[:,None]<belt
        m=np.maximum(m,cv2.dilate(arm.astype(np.uint8),np.ones((3,3))).astype(np.float32)); m=cv2.GaussianBlur(m,(0,0),.6)[...,None]
        Q=L.copy(); hands=(np.arange(H)[:,None]<H*.66)&(np.arange(H)[:,None]>=belt)&~legs; Q[hands]=0 # the arms of the walk go
        out.append(np.round(T*m+Q*(1-m)).clip(0,255).astype(np.uint8))
    return out
def feet(a,w=None): # how much lower the left boot is than the right one
    h,W=a.shape; c=W//2 if w is None else w; b=lambda s:np.where(s.any(1))[0].max() if s.any() else 0; return b(a[int(h*.8):,:c])-b(a[int(h*.8):,c:])
def make(plain):
    LEGS={}
    for base,top,ks in((931,94,(40,41,42,43,44)),(941,95,(45,46,47,48,49))):
        T=plain('low',top,False)
        for i,k in enumerate(ks):
            for m in(0,1): j=base+i+m*10*0+(100 if m else 0); EXTRA['low',j]=join(T,plain('low',k,bool(m))[0]); a=EXTRA['low',j][0][...,3]>127; LEGS[j]=feet(a)/4
    T=plain('low',90,True)
    for k in(85,86,87,88,89): EXTRA['low',900+k]=join(T,plain('low',k,False)[0],.485,.52,2) # walking to us and to the left
    # against the light, 42 of 100 as tall
    def dusk(q): p=q.astype(np.float32); g=p[...,:3]@np.float32([.3,.59,.11]); p[...,:3]=np.minimum((p[...,:3]*.45+g[...,None]*np.float32([.85,.42,.24])*.75)*1.0,p[...,3:]); return np.round(p.clip(0,255)).astype(np.uint8)
    EXTRA['brink',951]=[dusk(plain('brink',50,False)[0])]; q=dusk(plain('brink',84,True)[0]); EXTRA['brink',952]=[q]; q=dusk(plain('brink',20,True)[0]); EXTRA['brink',953]=[q]
    EXTRA['brink',954]=[dusk(plain('brink',28,False)[0])]
    return LEGS
if __name__=='__main__':
    import sys; sys.argv=['x']
    from auto import sprite
    L=make(sprite); print(L); r=[]
    for k in sorted(k for k in EXTRA if k[1]>=931 and k[1]<1000):
        s=EXTRA[k][0].astype(np.float32); f=(s[...,:3]+np.float32([112,72,98])*(1-s[...,3:]/255)).clip(0,255).astype(np.uint8); t=np.full((290,220,3),60,np.uint8); t[14:14+min(276,f.shape[0]),:min(220,f.shape[1])]=f[:276,:220]; cv2.putText(t,str(k[1]),(2,11),0,.4,(255,255,0),1); r.append(t)
    while len(r)%9: r.append(r[0]*0)
    cv2.imwrite('/tmp/sut/to.jpg',np.vstack([np.hstack(r[i:i+9]) for i in range(0,len(r),9)])[...,::-1])
