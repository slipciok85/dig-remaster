# what is really in suits.dat, over the old pictures: python3 viewpack.py file costume step [columns] [first last]
import sys,struct,zlib,numpy as np,cv2; a_=sys.argv[1:]; sys.argv=['x']
from allf import PL,pickle
try:
    from allf import FOLK
except ImportError: FOLK=None
F,_,_=pickle.load(open('f2.pkl','rb')); d=open(a_[0],'rb').read(); LO,HI=map(int,a_[1].split('-')); per=int(a_[2]); nc=int(a_[3]) if len(a_)>3 else 10; p=1028; n,=struct.unpack('<I',d[p:p+4]); p+=4; A=[]
for i in range(n): w,h,s,z=struct.unpack('<4I',d[p:p+16]); A.append((w,h,s,d[p+16:p+16+z])); p+=16+z
def art(i):
    w,h,s,z=A[i]
    if s&16:
        a,fl=struct.unpack('<2I',z[:8]); L=np.frombuffer(z[8:],'<i2')/16.; g=art(a); g=cv2.resize(g[:,::-1] if fl else g,(w,h),interpolation=cv2.INTER_AREA); return g*np.clip(L[None]-np.arange(h)[:,None],0,1)[...,None]
    b=np.frombuffer(zlib.decompress(z),np.uint8)[:w*h*4].reshape(4,h,w).transpose(1,2,0); return np.cumsum(b,axis=1,dtype=np.uint8).astype(np.float32)
m,a,b=struct.unpack('<III',d[p:p+12]); P=zlib.decompress(d[p+12:p+12+b]); q=0; J={}; T=[]
for _ in range(m):
    c,w,h,x,y,k,t=struct.unpack('<6iI',P[q:q+28]); parts=[struct.unpack('<i3f2i',P[q+28+24*e:q+52+24*e]) for e in range(t)]; q+=28+24*t+84; keep=P[q]; q+=1; on=np.zeros((h,w),np.uint8)
    if keep: on=np.unpackbits(np.frombuffer(P[q:q+(w*h+7)//8],np.uint8),bitorder='little')[:w*h].reshape(h,w)*128; q+=(w*h+7)//8
    if c not in F: continue
    j=J.get(c,-1)+1; J[c]=j
    if j>=len(F[c]) or not t: continue
    f=list(F[c][j]); FO=FOLK[f[3]] if FOLK is not None else f[4]
    m0=f[4]&FO
    if m0.sum()<25: T.append((0 if t else 1,c,j,int(m0.sum()),t)); continue
    yy,xx=np.where(f[4]); m0=m0[yy.min():yy.max()+1,xx.min():xx.max()+1]; M=40; S=1; o=np.zeros((h+2*M,w+2*M),bool); hh=min(h,m0.shape[0]); ww=min(w,m0.shape[1]); o[M:M+hh,M:M+ww]=m0[:hh,:ww]; g0=np.zeros_like(o,float)
    for ai,ax,ay,z,fl,cut in parts:
        g=art(ai)[...,3]; g=g[:,::-1] if fl else g; g=g[:cut] if cut else g; k_=z/4
        g=cv2.resize(g,None,fx=k_,fy=k_,interpolation=cv2.INTER_AREA) if min(g.shape)*k_>=1 else g[:1,:1]
        X=int(round(ax-x+M)); Y=int(round(ay-y+M)); x0,y0=max(0,X),max(0,Y); x1,y1=min(o.shape[1],X+g.shape[1]),min(o.shape[0],Y+g.shape[0])
        if x1>x0 and y1>y0: g0[y0:y1,x0:x1]=np.maximum(g0[y0:y1,x0:x1],g[y0-Y:y1-Y,x0-X:x1-X])
    n=g0>110; K=np.ones((5,5),np.uint8); od=cv2.dilate(o.astype(np.uint8),K)>0; nd=cv2.dilate(n.astype(np.uint8),K)>0
    miss=(n&~od).sum(); lost=(o&~nd).sum(); T.append((float(miss+lost)/max(1,n.sum()+o.sum())*2,c,j,int(o.sum()),int(n.sum())))
import collections
T.sort(reverse=True); B=collections.defaultdict(list)
for r in T: B[r[1]].append(r)
for c in sorted(B,key=lambda c:-sum(sorted([r[0] for r in B[c]])[-5:])):
    v=[r for r in B[c] if r[0]>.3]
    if v: print(c,len(B[c]),len(v),'worst',' '.join(f'{r[2]}:{r[0]:.2f}' for r in v[:14]))
