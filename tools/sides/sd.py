import sys,struct,zlib,numpy as np,cv2
sys.path.insert(0,'/home/claude/work/depth')
from rooms import load
P='/home/claude/src/scummvm/dists/engine-data/sides.dat'
def read():
    d=open(P,'rb').read(); n,re=struct.unpack('<ii',d[4:12]); i=12; R=[]
    for _ in range(n):
        k,w,h,z=struct.unpack('<iiiI',d[i:i+16]); i+=16; R.append((k,w,h,re,d[i:i+z])); i+=z
    return R
def planes(r):
    k,w,h,re,z=r; h&=0xffff; p=np.frombuffer(zlib.decompress(z),np.uint8).reshape(3,h,re*2); return np.cumsum(p.astype(np.int64),2).astype(np.uint8)
if __name__=='__main__':
    want=int(sys.argv[1]); from rooms import *
    import rooms
    R=load(); im=R[want]['img']; H=im.shape[0]
    for r in read():
        if r[0]!=want: continue
        v=planes(r); k,w,h,re,_=r; h&=0xffff; kind=v[1]>>1; sx=v[0].astype(int)|((v[1]&1).astype(int)<<8); sy=np.mgrid[0:h,0:re*2][0]+v[2].astype(int)-128
        print(k,w,h,re,'kinds',np.unique(kind,return_counts=True))
        o=np.zeros((h,re*2,3),np.uint8); ok=(kind==0)&(sy>=0)&(sy<H)&(sx<w); o[ok]=im[sy[ok],sx[ok]]
        full=np.hstack([o[:,:re],im[:,2:-2] if H==h else im[:h,2:-2],o[:,re:]]); cv2.imwrite('/tmp/sp/z.jpg',cv2.resize(full[...,::-1],None,fx=4,fy=4,interpolation=0))
