"""ways.dat: how the creatures move between their pictures. Where such a way folds a picture over, a part of it is seen twice, once mirrored.
Those places are taken out of the way and filled from what is around them, until nothing folds any more
python3 unfold.py ways.dat out.dat"""
import struct,zlib,sys,numpy as np,cv2
from multiprocessing import Pool
def read(f):
    b=open(f,'rb').read(); assert b[:4]==b'DRV1'; n,=struct.unpack_from('<i',b,4); E=[struct.unpack_from('<QQII',b,8+24*i) for i in range(n)]; F=[]
    for f_,t,o,s in E:
        x,y,w,h=struct.unpack_from('<hhBB',b,o); q=np.frombuffer(zlib.decompress(b[o+6:o+s]),np.int8).reshape(3,h,w).astype(np.int32); q[:,:,0]=np.cumsum(q[:,:,0],1)
        F.append((f_,t,x,y,((np.cumsum(q,2)+128)%256-128).astype(np.int8)))
    return F
def pack(F):
    n=len(F); o=8+24*n; H=[]; D=[]
    for f,t,x,y,d in F:
        d=d.astype(np.int32); q=d.copy(); q[:,:,1:]=d[:,:,1:]-d[:,:,:-1]; q[:,1:,0]=d[:,1:,0]-d[:,:-1,0]; z=zlib.compress(((q+128)%256-128).astype(np.int8).tobytes(),9); z=struct.pack('<hhBB',x,y,d.shape[2],d.shape[1])+z
        H.append(struct.pack('<QQII',f,t,o,len(z))); D.append(z); o+=len(z)
    return b'DRV1'+struct.pack('<i',n)+b''.join(H)+b''.join(D)
def folds(u,v):
    "how far each cell is from being folded, at the worst moment: below nothing it is; the borders between two cells are what counts"
    px,py=[np.pad(a,1,mode='edge') for a in (u,v)]; lo=np.full(u.shape,9.,np.float32)
    for dx in (0,1):
        for dy in (0,1):
            c=np.s_[1:-1,1:-1]; X=np.s_[1:-1,2*dx:px.shape[1]-2+2*dx]; Y=np.s_[2*dy:px.shape[0]-2+2*dy,1:-1]; sx,sy=(1 if dx else -1)/2.,(1 if dy else -1)/2.
            ux,vx=(px[X]-px[c])*sx,(py[X]-py[c])*sx; uy,vy=(px[Y]-px[c])*sy,(py[Y]-py[c])*sy
            for t in (-1,-.5,.5,1): lo=np.minimum(lo,(1+t*ux)*(1+t*vy)-t*t*uy*vx)
    return lo
def smooth(a,w,r):
    k=(0,0); s=cv2.GaussianBlur(w,k,r,borderType=cv2.BORDER_REPLICATE)+1e-6; return cv2.GaussianBlur(a*w,k,r,borderType=cv2.BORDER_REPLICATE)/s
def one(q,least=.22,rounds=60):
    f,t,x,y,d=q; u,v=d[0]/4.,d[1]/4.; u,v=u.astype(np.float32),v.astype(np.float32); doubt=(d[2]>0).astype(np.float32); lo=folds(u,v); n0=int((lo<0).sum())
    if not (lo<least).any(): return q,0,0
    w=np.ones_like(u)
    for i in range(rounds):
        bad=(lo<least).astype(np.uint8)
        if not bad.any(): break
        w=np.where(cv2.dilate(bad,np.ones((3,3),np.uint8))>0,w*.55,w); r=1.2+i*.12
        su,sv=smooth(u,w,r),smooth(v,w,r); m=cv2.GaussianBlur(cv2.dilate(bad,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),1.)
        m=np.minimum(1,m*1.6); u,v=u+(su-u)*m,v+(sv-v)*m; lo=folds(u,v)
    for i in range(80): # what still folds is no way at all: the whole of it is evened out
        if not (lo<.1).any(): break
        u,v=cv2.GaussianBlur(u,(0,0),2.),cv2.GaussianBlur(v,(0,0),2.); lo=folds(u,v)
    e=np.stack([np.clip(np.round(u*4),-127,127),np.clip(np.round(v*4),-127,127),d[2]]).astype(np.int8); return (f,t,x,y,e),n0,int((folds(e[0]/4.,e[1]/4.)<0).sum())
if __name__=='__main__':
    F=read(sys.argv[1]); assert pack(F)==open(sys.argv[1],'rb').read() or print('packs differently')
    with Pool(2) as p: R=p.map(one,F,16)
    n=[(a,b) for _,a,b in R]; print(len(F),'ways,',sum(a>0 for a,_ in n),'with folds,',sum(a for a,_ in n),'cells; now',sum(b>0 for _,b in n),'ways,',sum(b for _,b in n),'cells'); open(sys.argv[2],'wb').write(pack([q for q,_,_ in R]))
