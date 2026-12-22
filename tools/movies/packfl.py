# movies60.dat: how the picture moves between two frames of a movie. No picture data in it.
import numpy as np,cv2,zlib,struct,sys,glob,os
from prep import load,cuts
W,H,Q=64,40,.25
yy,xx=np.mgrid[0:200,0:320].astype(np.float32)
def warp(im,fx,fy): return cv2.remap(im,xx+fx,yy+fy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def up(a): return cv2.resize(a.astype(np.float32),(320,200),interpolation=cv2.INTER_LINEAR)
names=sorted(os.path.basename(x)[:-8] for x in glob.glob('/home/claude/work/dump/*.raw')); movies=[]; Q0=[]; tot=[0,0,0]
for n in names:
    F=load(n); a=np.memmap(f'fl/{n}.fl',np.int16).reshape(-1,5,100,160); assert len(a)==len(F)-1,(n,len(a),len(F))
    C=set(cuts(n,F)); rec=[]
    for i in range(len(a)):
        A,B=F[i],F[i+1]; diff=cv2.absdiff(A,B)
        if (i+1) in C: rec.append(b'\0'); tot[0]+=1; continue
        if diff.mean()<.05: rec.append(b'\1'); tot[1]+=1; continue
        p=np.stack([cv2.resize(a[i,c].astype(np.float32),(W,H),interpolation=cv2.INTER_AREA) for c in range(5)]); fl=p[:4]/64; s=max(1,int(np.ceil(np.percentile(abs(fl),99.9)/(126*Q)))); s=min(s,4)
        q=np.clip(np.round(fl/(Q*s)),-127,127).astype(np.int16); m=np.clip(np.round(p[4]/32767*15),0,15).astype(np.int16)
        g=q*Q*s; wa=warp(A,up(g[0]),up(g[1])); wb=warp(B,up(g[2]),up(g[3])); e=float(cv2.absdiff(cv2.GaussianBlur(wa,(0,0),2),cv2.GaussianBlur(wb,(0,0),2)).mean())
        if e>16 and e>.75*diff.mean(): rec.append(b'\0'); tot[2]+=1; continue
        if i%40==7:
            M=up(m/15.)[...,None]; mid=wa*M+wb*(1-M); f=a[i].astype(np.float32); Mf=up(f[4]/32767)[...,None]; full=warp(A,up(f[0]/64),up(f[1]/64))*Mf+warp(B,up(f[2]/64),up(f[3]/64))*(1-Mf); Q0.append(10*np.log10(65025/max(((mid-full)**2).mean(),1e-2)))
        d=np.concatenate([q,m[None]]); x=np.diff(d,axis=2,prepend=0); x[:,1:,0]=d[:,1:,0]-d[:,:-1,0]
        rec.append(bytes([1+s])+zlib.compress(x.astype(np.int8).tobytes(),9))
    movies.append((n,rec)); print(n,len(rec),sum(map(len,rec))//1024,'KB',flush=True)
head=b'DRM1'+struct.pack('<iii',len(movies),W,H); size=len(head)+sum(20+4*(len(r)+1) for _,r in movies); body=b''
idx=b''; blobs=[]
for n,r in movies:
    idx+=n.encode().ljust(15,b'\0')+bytes([2 if n=='sq14sc07' else 1])+struct.pack('<i',len(r)); o=[]
    for b in r: o.append(size); blobs.append(b); size+=len(b)
    o.append(size); idx+=np.array(o,'<u4').tobytes()
open(sys.argv[1],'wb').write(head+idx+b''.join(blobs)); print('total MB',size/1e6,'cut/still/unsure',tot,'quality vs full maps dB',np.percentile(Q0,[5,25,50]))
