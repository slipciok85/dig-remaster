"the same for the drawings between two paintings: evenmid.py between.dat out.dat   (after even.py: /tmp/tones.pkl are the tones of the paintings as they were)"
import numpy as np,struct,zlib,sys,pickle
from even import who,gain,weight
from tones import mode
T=pickle.load(open('/tmp/tones.pkl','rb'))
def navy(c,a):
    q=c.astype(int); r,g,b=q[...,0],q[...,1],q[...,2]; m=(a>14)&(b>r+8)&(b>g+6)&(q.max(2)<120)&(q.max(2)>26); return mode(q[m])
def drawing(b,p):
    n=b[0]; pal=np.frombuffer(b[1:1+3*n],np.uint8).reshape(n,3).copy(); return pal
if __name__=='__main__':
    b=open(sys.argv[1],'rb').read(); assert b[:4]==b'DRB2'; na,n=struct.unpack_from('<ii',b,4); p=12; o=[b[:12]]; done=0
    for _ in range(n):
        i,j,fl,dx,dy=struct.unpack_from('<3H2h',b,p); o.append(b[p:p+10]); p+=10; w_=who(T[i]) if i<714 else None; w2=who(T[j]) if j<714 else None
        for t in range(fl>>1):
            w,h,x,y,size=struct.unpack_from('<2H2hI',b,p); d=b[p+12:p+12+size]; p+=12+size
            if w_ and w_==w2:
                k=d[0]; pal=np.frombuffer(d[1:1+3*k],np.uint8).reshape(k,3).copy(); z=np.frombuffer(zlib.decompress(d[1+3*k:]),np.uint8); I=z[:w*h].reshape(h,w).copy(); A=z[w*h:].reshape(h,w); c=pal[I]; m=navy(c,A)
                if m is not None:
                    g=np.clip(gain({'navy':(m,1)},w_),.72,1.6)
                    if np.abs(g-1).max()>=.045:
                        W=weight(np.dstack([c.astype(np.float32),A.astype(np.float32)*17])); on=A>0; cnt=np.bincount(I[on],minlength=k); s=np.bincount(I[on],W[on],minlength=k)/np.maximum(cnt,1); new=pal.astype(np.float32); more=[]
                        hi=np.bincount(I[on],W[on]>.5,minlength=k)
                        for e in range(k):
                            if not cnt[e]: continue
                            if .12<s[e]<.88 and min(hi[e],cnt[e]-hi[e])>12 and k+len(more)<255: # some of its pixels are cloth and others are not
                                u=on&(I==e)&(W>.5); v=W[u].mean(); I[u]=k+len(more); more.append(pal[e]*(1+(g-1)*v)); r=on&(I==e); new[e]=pal[e]*(1+(g-1)*(W[r].mean() if r.any() else 0))
                            else: new[e]=pal[e]*(1+(g-1)*s[e])
                        pal=np.clip(np.vstack([new]+[np.array(more).reshape(-1,3)]),0,255).round().astype(np.uint8); d=bytes([len(pal)])+pal.tobytes()+zlib.compress(I.tobytes()+A.tobytes(),9); done+=1
            o.append(struct.pack('<2H2hI',w,h,x,y,len(d))+d)
    assert p==len(b); open(sys.argv[2],'wb').write(b''.join(o)); print(done,'drawings recoloured')
