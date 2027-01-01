"""poses of beasts.dat: B.pose[costume] -> list of dicts(w,h,x,y,kind,fine,parts,key)"""
import struct,zlib,numpy as np
def read(f='/home/claude/work/testdata/beasts.dat'):
    d=open(f,'rb').read(); assert d[:4]==b'DRS5'; cls=np.frombuffer(d,np.uint8,256,4+768); a=4+768+256; n,=struct.unpack_from('<I',d,a); a+=4; art=[]
    for _ in range(n): w,h,s,z=struct.unpack_from('<4I',d,a); a+=16; art.append((w,h,s,a,z)); a+=z
    cnt,whole,pk=struct.unpack_from('<3I',d,a); a+=12; m=zlib.decompress(d[a:a+pk]); a+=pk; P=[]; b=0
    for _ in range(cnt):
        c,w,h,x,y,k,np_=struct.unpack_from('<6iI',m,b); b+=28; parts=[]
        for _ in range(np_): parts.append(struct.unpack_from('<i3f2i',m,b)); b+=24
        key,=struct.unpack_from('<I',m,b); b+=4+80; r=m[b]; b+=1
        rest=None
        if r: rest=np.unpackbits(np.frombuffer(m,np.uint8,(w*h+7)//8,b),bitorder='little')[:w*h].reshape(h,w); b+=(w*h+7)//8
        P.append(dict(c=c,w=w,h=h,x=x,y=y,kind=k&255 if k>255 else k,fine=k>>8 if k>255 else 0,parts=parts,key=key,rest=rest))
    pl={}; n,=struct.unpack_from('<I',d,a); a+=4
    for _ in range(n): c,=struct.unpack_from('<i',d,a); pl[c]=np.frombuffer(d,np.uint8,768,a+4).reshape(256,3); a+=4+768
    return d,cls,art,P,pl
def art(d,A,i,state=0):
    w,h,s,a,z=A[i]
    if s&32: raise ValueError('waves')
    p=np.frombuffer(zlib.decompress(d[a:a+z]),np.uint8)[:w*h*4].reshape(4,h,w).transpose(1,2,0); return np.cumsum(p,axis=1,dtype=np.uint8)
