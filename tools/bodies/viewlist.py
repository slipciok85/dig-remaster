# what is really in suits.dat, over the old pictures: python3 viewpack.py file costume step [columns] [first last]
import os,sys,struct,zlib,numpy as np,cv2; a_=sys.argv[1:]; sys.argv=['x']
BX,BY=map(int,os.environ.get("BOX","200x190").split("x"))
from allf import PL,pickle
F,_,_=pickle.load(open('f2.pkl','rb')); d=open(a_[0],'rb').read(); WANT={int(q.split(':')[0]):{int(v) for v in q.split(':')[1].split(',')} for q in a_[2:]}; nc=int(a_[1]); p=1028; n,=struct.unpack('<I',d[p:p+4]); p+=4; A=[]
for i in range(n): w,h,s,z=struct.unpack('<4I',d[p:p+16]); A.append((w,h,s,d[p+16:p+16+z])); p+=16+z
def art(i):
    w,h,s,z=A[i]
    if s&16:
        a,fl=struct.unpack('<2I',z[:8]); L=np.frombuffer(z[8:],'<i2')/16.; g=art(a); g=cv2.resize(g[:,::-1] if fl else g,(w,h),interpolation=cv2.INTER_AREA); return g*np.clip(L[None]-np.arange(h)[:,None],0,1)[...,None]
    b=np.frombuffer(zlib.decompress(z),np.uint8)[:w*h*4].reshape(4,h,w).transpose(1,2,0); return np.cumsum(b,axis=1,dtype=np.uint8).astype(np.float32)
m,a,b=struct.unpack('<III',d[p:p+12]); P=zlib.decompress(d[p+12:p+12+b]); q=0; J={}; TT={}
for _ in range(m):
    c,w,h,x,y,k,t=struct.unpack('<6iI',P[q:q+28]); parts=[struct.unpack('<i3f2i',P[q+28+24*e:q+52+24*e]) for e in range(t)]; q+=28+24*t+84; keep=P[q]; q+=1; on=np.zeros((h,w),np.uint8)
    if keep: on=np.unpackbits(np.frombuffer(P[q:q+(w*h+7)//8],np.uint8),bitorder='little')[:w*h].reshape(h,w)*128; q+=(w*h+7)//8
    if c not in WANT: continue
    j=J.get(c,-1)+1; J[c]=j; T=TT.setdefault(c,[])
    if j not in WANT[c]: continue
    f=list(F[c][j]); f[4]=f[4]&(f[3]>=8) if c in(68,137,138,158) else f[4]; yy,xx=np.where(f[4]); px=f[3][yy.min():yy.max()+1,xx.min():xx.max()+1]; S=4; M=14; W=(w+2*M)*S; H=(h+2*M)*S; bg=np.zeros((H,W,3),np.float32)+[112,72,100]; old=bg.copy()
    big=lambda z:cv2.resize(z.astype(np.uint8),None,fx=S,fy=S,interpolation=cv2.INTER_NEAREST)
    o=big(f[4][yy.min():yy.max()+1,xx.min():xx.max()+1])>0; col=cv2.resize(PL[px].clip(0,255),None,fx=S,fy=S,interpolation=cv2.INTER_NEAREST); r=old[M*S:M*S+h*S,M*S:M*S+w*S]; r[o]=col[o]
    if t:
        r=bg[M*S:M*S+h*S,M*S:M*S+w*S]; o=big(on>>7)>0; r[o]=col[o]
        for ai,ax,ay,z,fl,cut in parts:
            g=art(ai); g=cv2.resize(g,None,fx=z,fy=z,interpolation=cv2.INTER_AREA) if z!=1 else g; g=g[:,::-1] if fl else g; g=g[:cut] if cut else g; X=int(round((ax-x+M)*S)); Y=int(round((ay-y+M)*S)); x0,y0=max(0,X),max(0,Y); x1,y1=min(W,X+g.shape[1]),min(H,Y+g.shape[0])
            if x1>x0 and y1>y0: g=g[y0-Y:y1-Y,x0-X:x1-X]; bg[y0:y1,x0:x1]=g[...,:3]+bg[y0:y1,x0:x1]*(1-g[...,3:]/255)
    else: bg[:]=0
    m_=8*S; im=np.hstack([old[m_:-m_,m_:-m_],bg[m_:-m_,m_:-m_]]); s=min((BX-4)/im.shape[1],(BY-14)/im.shape[0]); im=cv2.resize(im,None,fx=s/1.0,fy=s,interpolation=cv2.INTER_AREA); t_=np.zeros((BY,BX,3),np.uint8); t_[14:14+im.shape[0],:im.shape[1]]=im.clip(0,255); cv2.putText(t_,f'{c}/{j} {[round(e[3],2) for e in parts]}',(1,11),0,.36,(255,255,0),1); T.append(t_)
T=[]
for c in WANT:
    T+=TT.get(c,[])
    while len(T)%nc: T.append(np.zeros((BY,BX,3),np.uint8))
cv2.imwrite('/tmp/sut/vl.jpg',np.vstack([np.hstack(T[i:i+nc]) for i in range(0,len(T),nc)])[...,::-1])
