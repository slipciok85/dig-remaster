"""pictures of the game that nobody had seen before -> poses of suits.dat: python3 addpose.py pictures suits.dat out
pictures: what the test version writes to /tmp/rm_poses. Which painting they show is said in WHAT; what is no person goes on as a thing"""
import struct,zlib,sys,numpy as np; sys.path[:0]=['/home/claude/work/drawn']
FN=16777619
def key(m,c,w,h,x,y):
    k=(2166136261^c)&0xFFFFFFFF
    for v in (w,h,(x+999)&0xFFFFFFFF,(y+999)&0xFFFFFFFF): k=((k*FN)&0xFFFFFFFF)^v
    k&=0xFFFFFFFF
    # as in keyhash.c: the last one is without another turn
    for v in m.ravel().tolist(): k=((k^v)*FN)&0xFFFFFFFF
    return k
def glance(m):
    h,w=m.shape; o=bytearray()
    for j in range(10):
        for i in range(8): v=m[j*h//10:(j+1)*h//10,i*w//8:(i+1)*w//8]; o.append(int(np.bincount(v.ravel(),minlength=1).argmax()) if v.size else 0)
    return bytes(o)
def low172(on,px,x,y): xs=np.arange(on.shape[1])[None]+x; return on&(xs<240)      # the rock lies left of him
def under(art_,ax,ay,cut):
    "what does not belong to him: he stands there in every one of these pictures"
    import cv2; from acts import load,art
    im=art(load('/home/claude/work/drawn/match/suits.before')[0],art_)[...,3]>100; im=im[:cut] if cut else im
    def f(on,px,x,y):
        him=np.zeros(on.shape,bool); ys,xs=np.nonzero(on)
        for v,u in zip(ys,xs):
            a,b=int((u+x+.5-ax)*8),int((v+y+.5-ay)*8); him[v,u]=0<=a<im.shape[1] and 0<=b<im.shape[0] and im[max(0,b-6):b+7,max(0,a-6):a+7].any()
        n,l,st,_=cv2.connectedComponentsWithStats(on.astype(np.uint8),connectivity=8); mine={int(k) for k in np.unique(l[him&on])}-{0}
        if any(st[k,4]>900 for k in mine): return None # something large is before him: nothing of him is seen
        for k in mine: him|=l==k
        return on&~him
    return f
SAME={403:94} # hidden paintings whose own one had been left out: nobody was there for a moment
# more hidden ones, in the place of paintings that nobody uses: number -> (size, the one it is made from, seen from this column on, down to this line, where its corner is)
MORE={90:(445,151,73,107.8,55.5),92:(445,151,73,107.8,53.5),93:(445,151,73,107.8,50.5),113:(445,151,73,107.8,48.5)}
def low126(x,y,w,h): a={70:90,38:90,68:92,65:93,63:113}[y]; return [(a,*MORE[a][3:],1.,0,0)],lambda on,px,x,y:on&False   # he comes up from behind the rock
def more(b):
    "the table of the paintings with these in it"
    o=4+768+256; n,=struct.unpack_from('<I',b,o); o+=4; head=b[:o]; L=[]
    for i in range(n): w,h,s,z=struct.unpack_from('<4I',b,o); L.append((w,h,s,b[o+16:o+16+z])); o+=16+z
    for i,(like,x0,y0,ax,ay) in MORE.items():
        assert L[i][:2]==(2,2); w,h,s,z=L[like]; base=struct.unpack_from('<II',z,0); X=ax+(np.arange(w)+.5)/8; last=np.where(X<x0,0,(y0-ay)*8); L[i]=(w,h,s,struct.pack('<II',*base)+(last*16).round().astype('<i2').tobytes())
    return head+b''.join(struct.pack('<4I',w,h,s,len(z))+z for w,h,s,z in L)+b[o:]
def same(b):
    o=4+768+256; n,=struct.unpack_from('<I',b,o); o+=4
    for i in range(n):
        w,h,s,z=struct.unpack_from('<4I',b,o)
        if i in SAME: print(i,'was',struct.unpack_from('<2I',b,o+16)); struct.pack_into('<I',b,o+16,SAME[i])
        o+=16+z
WHAT={126:low126,102:([(42,127.75,73.75,1.,0,186)],under(42,127.75,73.75,186)),172:([(596,251.5,11.5,1.,0,0)],low172)}
def main(pics,src,dst):
    b=open(src,'rb').read(); cls=np.frombuffer(b[4+768:4+768+256],np.uint8); b=bytearray(b); same(b); b=more(bytes(b)); o=4+768+256; n,=struct.unpack_from('<I',b,o); o+=4
    for _ in range(n): w,h,s,z=struct.unpack_from('<4I',b,o); o+=16+z
    c0,whole,pk=struct.unpack_from('<3I',b,o); m=zlib.decompress(b[o+12:o+12+pk]); tail=b[o+12+pk:]; assert len(m)==whole
    d=open(pics,'rb').read(); a=0; new=[]; seen=set()
    while a+20<=len(d):
        c,x,y,w,h=struct.unpack_from('<5i',d,a); a+=20; px=np.frombuffer(d[a:a+w*h],np.uint8).reshape(h,w); a+=w*h; on=np.frombuffer(d[a:a+w*h],np.uint8).reshape(h,w)>0; a+=w*h
        if c not in WHAT: continue
        parts,rest=WHAT[c](x,y,w,h) if callable(WHAT[c]) else WHAT[c]; k=np.where(on,cls[px],0).astype(np.uint8); q=key(k,c,w,h,x,y)
        if q in seen: continue
        seen.add(q); r=rest(on,px,x,y)
        if r is None: print(c,w,h,'he is not seen'); continue
        new.append(struct.pack('<6iI',c,w,h,x,y,2,len(parts))+b''.join(struct.pack('<i3f2i',*p) for p in parts)+struct.pack('<I',q)+glance(k)+(b'\1'+np.packbits(r.astype(np.uint8).ravel(),bitorder='little').tobytes() if r.any() else b'\0')); print(c,w,h,x,y,'%08x'%q,int(on.sum()),int(r.sum()))
    m+=b''.join(new); z=zlib.compress(m,9); open(dst,'wb').write(b[:o]+struct.pack('<3I',c0+len(new),len(m),len(z))+z+tail); print(c0,'+',len(new),'poses')
if __name__=='__main__': main(*sys.argv[1:4])
