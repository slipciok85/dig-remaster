"""what the 94 costumes with an action of their own look like as they are painted now: python3 acts.py -> /tmp/acts.jpg"""
import struct,zlib,collections,numpy as np,cv2,sys
def load(p='/home/claude/work/testdata/suits.dat',q='/home/claude/work/testdata/suitsnew.dat'):
    b=open(p,'rb').read(); o=4+768+256; n,=struct.unpack_from('<I',b,o); o+=4; A=[]
    for _ in range(n): w,h,s,z=struct.unpack_from('<4I',b,o); A.append([w,h,s,b[o+16:o+16+z]]); o+=16+z
    c,wh,pk=struct.unpack_from('<3I',b,o); o+=12; m=zlib.decompress(b[o:o+pk]); d=0; P=[]
    for _ in range(c):
        co,w,h,x,y,k,parts=struct.unpack_from('<6iI',m,d); d+=28; L=[]
        for i in range(parts): L.append(struct.unpack_from('<i3f2i',m,d)); d+=24
        key,=struct.unpack_from('<I',m,d); d+=4+80; r=m[d]; d+=1
        mask=np.unpackbits(np.frombuffer(m,np.uint8,(w*h+7)//8,d),bitorder='little')[:w*h].reshape(h,w)>0 if r else None
        if r: d+=(w*h+7)//8
        P.append(dict(costume=co,w=w,h=h,x=x,y=y,kind=k&255,fine=max(2,min(16,k>>8)) if k>255 else 8,parts=L,key=key,rest=bool(r),mask=mask))
    a=open(q,'rb').read(); assert a[:4]==b'DRN1'; o=8; n,=struct.unpack_from('<I',a,o); o+=4
    for _ in range(n): i,w,h,s,z=struct.unpack_from('<5I',a,o); A[i]=[w,h,s,a[o+20:o+20+z]]; o+=20+z
    return A,P
def art(A,i):
    w,h,s,z=A[i]; beh=bool(s&16); wav=bool(s&32); s&=15
    if beh:
        base,flip=struct.unpack_from('<II',z,0); r=art(A,base)
        if r is None: return None
        r=cv2.resize(r[:,::-1] if flip else r,(w,h),interpolation=cv2.INTER_AREA); last=np.frombuffer(z[8:8+2*w],np.int16)/16.; m=np.clip(last[None]-np.arange(h)[:,None],0,1); return (r*m[...,None]).astype(np.uint8)
    if wav: return None
    d=np.frombuffer(zlib.decompress(z),np.uint8).reshape(s*4,h,w)[:4]; return np.cumsum(d,axis=2,dtype=np.uint8).transpose(1,2,0)
def show(A,p,H=96,bg=(70,62,72)):
    "the painting of a pose, from the feet, H lines for 72 of the game"
    k=H/72; W=int(H*1.0); c=np.zeros((H,W,3),np.float32)+np.float32(bg)
    for (i,ax,ay,sc,fl,cut) in p['parts']:
        a=art(A,i)
        if a is None: continue
        a=a[:,::-1] if fl else a; e=sc*k/p['fine']; a=cv2.resize(a,(max(1,int(a.shape[1]*e)),max(1,int(a.shape[0]*e))),interpolation=cv2.INTER_AREA).astype(np.float32)
        x=int(W/2+ax*k); y=int(H*.94+ay*k); X0,Y0,X1,Y1=max(0,x),max(0,y),min(W,x+a.shape[1]),min(H,y+a.shape[0])
        if X1>X0 and Y1>Y0: q=a[Y0-y:Y1-y,X0-x:X1-x]; c[Y0:Y1,X0:X1]=c[Y0:Y1,X0:X1]*(1-q[...,3:]/255)+q[...,[2,1,0]]
    return c.astype(np.uint8)
if __name__=='__main__':
    A,P=load(); C=collections.defaultdict(list)
    for p in P: C[p['costume']].append(p)
    walk={18,14,16,15,17}; K=sorted((k for k in C if k not in walk and sum(p['kind']==2 for p in C[k])>.3*len(C[k])),key=lambda k:-len(C[k])); R=[]
    for k in K:
        L=[p for p in C[k] if p['kind']==2]; I=np.linspace(0,len(L)-1,9).round().astype(int); r=np.hstack([show(A,L[i]) for i in I]); cv2.putText(r,'%d: %d'%(k,len(L)),(3,14),0,.45,(255,255,255),1); R.append(r)
    R+=[R[0]*0]*((-len(R))%2); cv2.imwrite('/tmp/acts.jpg',np.vstack([np.hstack(R[i:i+2]) for i in range(0,len(R),2)]),[1,86]); print(len(K))
