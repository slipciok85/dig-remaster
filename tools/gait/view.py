import sys,numpy as np,cv2
import struct,zlib
class real:
    @staticmethod
    def read(f):
        "the paintings of suits.dat: (states, RGBA of every state, width, height)"
        d=open(f,'rb').read(); assert d[:4]==b'DRS5',d[:4]; p=1028; n,=struct.unpack('<I',d[p:p+4]); p+=4; o=[]
        for i in range(n):
            w,h,s,z=struct.unpack('<4I',d[p:p+16]); b=d[p+16:p+16+z]; p+=16+z
            if s&16: o.append((s,None,w,h)); continue
            k=s&15; q=np.frombuffer(zlib.decompress(b),np.uint8).reshape(k*4,h,w); a=np.cumsum(q[:4].astype(np.uint32),axis=2).astype(np.uint8); o.append((s,[a.transpose(1,2,0)]+[((a.astype(int)+q[4*m:4*m+4])&255).astype(np.uint8).transpose(1,2,0) for m in range(1,k)],w,h))
        return o,d[p:]
_A=None
def arts():
    global _A
    if _A is None: _A=real.read('/home/claude/work/testdata/suits.dat')[0]
    return _A
def poses():
    "the pictures of the game and what is painted for them: costume, size, place, parts (painting, x, y, scale, mirrored, cut)"
    _,d=real.read('/home/claude/work/testdata/suits.dat'); cnt,whole,packed=struct.unpack_from('<III',d,0); m=zlib.decompress(d[12:12+packed]); q=0; o=[]
    for i in range(cnt):
        c,w,h,x,y,kind,parts=struct.unpack_from('<6iI',m,q); q+=28; P=[]
        for k in range(parts): P.append(struct.unpack_from('<i3f2i',m,q)); q+=24
        key,=struct.unpack_from('<I',m,q); q+=84; r=m[q]; q+=1; q+=(w*h+7)//8 if r else 0
        o.append(dict(c=c,w=w,h=h,x=x,y=y,kind=kind,parts=P,key=key,rest=bool(r)))
    assert q==len(m); return o
def art(i): return arts()[i][1][0].astype(np.float32)   # premultiplied RGBA
def bg(q,v=90): q=q.astype(np.float32); return (q[...,:3]+v*(1-q[...,3:]/255)).clip(0,255).astype(np.uint8)
def grid(q,s=2,step=20):
    im=cv2.resize(bg(q,150)[...,::-1],None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC); h,w=im.shape[:2]
    for x in range(0,w,step*s): cv2.line(im,(x,0),(x,h),(255,255,255) if (x//s)%100 else (0,255,255),1); (x//s)%100 or cv2.putText(im,str(x//s),(x+2,12),0,.45,(0,0,255),1)
    for y in range(0,h,step*s): cv2.line(im,(0,y),(w,y),(255,255,255) if (y//s)%100 else (0,255,255),1); (y//s)%100 or cv2.putText(im,str(y//s),(2,y+12),0,.45,(0,0,255),1)
    return im
if __name__=='__main__':
    L=[grid(art(int(a))) for a in sys.argv[1:]]; H=max(q.shape[0] for q in L); cv2.imwrite('/tmp/g.jpg',np.hstack([cv2.copyMakeBorder(q,0,H-q.shape[0],0,20,cv2.BORDER_CONSTANT) for q in L]),[1,92])
