"the pictures of the creatures, what is painted for them, and the measured ways between them"
import sys,struct,zlib,pickle,ctypes,glob,os,numpy as np,cv2
sys.path[:0]=['/home/claude/work/py','/home/claude/work/gait']
K=ctypes.CDLL('/home/claude/work/turn/keyhash.so'); K.keyof_.restype=ctypes.c_uint32; K.keyof_.argtypes=[ctypes.c_char_p]+[ctypes.c_int]*6
def key32(c,q):
    px,on,x,y=q; m=np.where(on,px,0).astype(np.uint8); return K.keyof_(m.tobytes(),int(m.size),int(c),int(px.shape[1]),int(px.shape[0]),int(x),int(y))
_at=np.array([[np.cos((2*x+1)*u*np.pi/16)*(.5 if u else .353553391) for x in range(8)] for u in range(8)],np.float32); _or=[]
for _s in range(15):
    for _k in range(8):
        _u=_k if _s&1 else _s-_k; _v=_s-_u
        if 0<=_u<8 and 0<=_v<8: _or.append(_u*8+_v)
_q=np.array([1+.42*(o//8+o%8) for o in _or],np.float32)
def plane(b,p,w,h,q0):
    bw,bh=(w+7)//8,(h+7)//8; n=bw*bh; v=(np.frombuffer(b,np.uint8,n*64,p).astype(np.int32)|np.frombuffer(b,np.uint8,n*64,p+n*64).astype(np.int32)<<8).astype(np.uint16).astype(np.int16).reshape(64,n).astype(np.float32)
    dc=v[0].reshape(bh,bw).copy(); dc[:,0]=np.cumsum(dc[:,0]); v[0]=np.cumsum(dc,1).ravel(); c=np.zeros((n,64),np.float32); c[:,_or]=(v*(_q*q0)[:,None]).T; c=c.reshape(n,8,8)
    r=np.einsum('nuv,vx->nux',c,_at); r=np.einsum('nux,uy->nyx',r,_at)+128.5; return np.clip(r,0,255).astype(np.uint8).reshape(bh,bw,8,8).transpose(0,2,1,3).reshape(bh*8,bw*8)[:h,:w],p+n*128
def painting(b,p):
    w,h,q,z=struct.unpack_from('<iifi',b,p); raw=zlib.decompress(b[p+16:p+16+z]); p+=16+z; y,a=plane(raw,0,w,h,q); r,a=plane(raw,a,w//2,h//2,q*1.5); u,a=plane(raw,a,w//2,h//2,q*1.5)
    r,u=[cv2.resize(k,(w,h),interpolation=cv2.INTER_LINEAR).astype(np.float32)-128 for k in (r,u)]; y=y.astype(np.float32); return np.stack([y+1.402*r,y-.714*r-.344*u,y+1.772*u],-1).clip(0,255),p
def gray(b,p):
    w,h,z=struct.unpack_from('<iii',b,p); return np.cumsum(np.frombuffer(zlib.decompress(b[p+12:p+12+z]),np.uint8).reshape(h,w).astype(np.uint32),1).astype(np.uint8),p+12+z
class Beasts:
    def __init__(s,f='/home/claude/work/testdata/beasts.dat'):
        s.d=d=open(f,'rb').read(); assert d[:4]==b'DRS5'; p=1028; n,=struct.unpack('<I',d[p:p+4]); p+=4; s.a=[]
        for i in range(n):
            w,h,st,z=struct.unpack('<4I',d[p:p+16]); s.a.append((w,h,st,p+16,z)); p+=16+z
        cnt,whole,packed=struct.unpack_from('<III',d,p); m=zlib.decompress(d[p+12:p+12+packed]); q=0; s.p=[]
        for i in range(cnt):
            c,w,h,x,y,kind,parts=struct.unpack_from('<6iI',m,q); q+=28; P=[]
            for k in range(parts): P.append(struct.unpack_from('<i3f2i',m,q)); q+=24
            key,=struct.unpack_from('<I',m,q); q+=84; r=m[q]; q+=1; q+=(w*h+7)//8 if r else 0
            s.p.append(dict(c=c,w=w,h=h,x=x,y=y,kind=kind,parts=P,key=key,rest=bool(r)))
        assert q==len(m); s.by={(o['c'],o['key']):i for i,o in enumerate(s.p)}; s.cache={}
    def art(s,i):
        if i not in s.cache:
            w,h,st,p,z=s.a[i]; k=st&15
            if st&32: c,e=painting(s.d,p); g,e=gray(s.d,e); s.cache[i]=np.dstack([c*(g[...,None]/255.),g]).round().astype(np.uint8); return s.cache[i]
            assert not st&16; q=np.frombuffer(zlib.decompress(s.d[p:p+z]),np.uint8).reshape(k*4,h,w); s.cache[i]=np.cumsum(q[:4].astype(np.uint32),axis=2).astype(np.uint8).transpose(1,2,0)
            if len(s.cache)>300: s.cache.pop(next(iter(s.cache)))
        return s.cache[i]
O,pic,room=pickle.load(open('/home/claude/work/side/ways.pkl','rb'))
if __name__=='__main__':
    B=Beasts(); print(len(B.a),'paintings',len(B.p),'poses'); n=m=0; miss={}
    for (c,a),q in pic.items():
        k=key32(c,q); n+=1
        if (c,k) in B.by: m+=1
        else: miss[c]=miss.get(c,0)+1
    print(n,'pictures, painted',m,'not',miss); import collections
    print(collections.Counter(len(p['parts']) for p in B.p), collections.Counter(p['kind'] for p in B.p).most_common(5)); print(B.p[10])
