"the shirt and the boots of somebody have the same colour in every painting of him: even.py out.dat out_between.dat"
import numpy as np,cv2,sys,struct,zlib,pickle
from view import real,arts,bg
from tones import tones,mode
AIM={'L':np.array([20.,21.,51.]),'B':np.array([17.,23.,46.])}
def who(t): 
    if t is None or t['navy'][0] is None: return None
    n,g=t['navy'][1],t['grey'][1]; return 'B' if g>2500 else 'L' if n>7000 else None
def weight(q):
    "how much of a pixel is the blue of the cloth. q: colours that are not multiplied by their alpha, and alpha"
    r,g,b,a=(q[...,k].astype(np.float32) for k in range(4)); mx=np.maximum(b,1); up=np.maximum(r,g); w=np.clip(((b-up)/mx-.12)/.14,0,1)*np.clip((118-b)/26,0,1)
    core=((b>up+8)&(b<112)&(b>26)&(a>200)).astype(np.uint8); core=cv2.morphologyEx(core,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); n,l,st,_=cv2.connectedComponentsWithStats(core,connectivity=8); keep=np.zeros(n,np.uint8); keep[1:]=st[1:,4]>=260; m=keep[l]
    return w*cv2.GaussianBlur(cv2.dilate(m,np.ones((7,7),np.uint8)).astype(np.float32),(0,0),1.2)
def gain(t,p): return np.clip(AIM[p]/np.maximum(t['navy'][0],1),.72,1.6)
def recolour(q,k,w=None):
    "q: multiplied by alpha, uint8"
    f=q.astype(np.float32); a=np.maximum(f[...,3:],1); c=np.dstack([np.minimum(f[...,:3]*255/a,255),q[...,3].astype(np.float32)]); w=weight(c) if w is None else w; g=1+(k[None,None]-1)*w[...,None]; o=q.copy(); o[...,:3]=np.minimum(np.round(f[...,:3]*g),q[...,3:]).astype(np.uint8); return o,w
def pack(S):
    base=S[0].astype(np.uint8); p=[np.diff(base.transpose(2,0,1).astype(np.int16),axis=2,prepend=0).astype(np.uint8)]
    for s in S[1:]: p.append((s.astype(np.int16)-base).transpose(2,0,1).astype(np.uint8))
    return zlib.compress(np.concatenate(p).tobytes(),9)
def rewrite(src,dst,L):
    "L: number -> new states. Everything else stays as it is"
    d=open(src,'rb').read(); p=1028; n,=struct.unpack_from('<I',d,p); p+=4; o=[d[:p]]
    for i in range(n):
        w,h,s,z=struct.unpack_from('<4I',d,p); b=d[p+16:p+16+z]; p+=16+z
        if i in L: assert L[i][0].shape[:2]==(h,w) and len(L[i])==s&15; b=pack(L[i])
        o.append(struct.pack('<4I',w,h,s,len(b))+b)
    o.append(d[p:]); open(dst,'wb').write(b''.join(o))
if __name__=='__main__':
    T=pickle.load(open('/tmp/tones.pkl','rb')); L={}; K={}
    for i,t in T.items():
        p=who(t) if 31<=i<714 else None
        if not p: continue
        k=gain(t,p)
        if np.abs(k-1).max()<.045: continue
        S=[]; w=None
        for s in arts()[i][1]: q,w=recolour(s,k,w); S.append(q)
        L[i]=S; K[i]=k
    pickle.dump(K,open('/tmp/gains.pkl','wb')); print(len(L),'paintings'); rewrite('/home/claude/work/testdata/suits.dat',sys.argv[1],L)
