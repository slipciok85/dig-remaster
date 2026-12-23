# all pictures of all costumes, from the player's own disc image
import struct,numpy as np,pickle
D=open('/home/claude/work/inst/gamedata/dig.la1','rb').read(); R=open('/home/claude/work/inst/gamedata/dig.la0','rb').read()
def blk(d,p): return d[p:p+4],struct.unpack('>I',d[p+4:p+8])[0]
# directory of costumes: DCOS: count, room bytes, offsets
i=R.find(b'DCOS'); n=struct.unpack('<H',R[i+8:i+10])[0]; rooms=R[i+10:i+10+n]; offs=struct.unpack(f'<{n}I',R[i+10+n:i+10+5*n])
i=D.find(b'LOFF'); k=D[i+8]; loff={D[i+9+5*j]:struct.unpack('<I',D[i+10+5*j:i+14+5*j])[0] for j in range(k)}
def kids(p,e):
    while p<e-8:
        t,z=blk(D,p)
        if z<8: break
        yield t,p,z; p+=z
def palette(room):
    p=loff[room]; j=D.find(b'APAL',p-8,p+3000000); return np.frombuffer(D[j+8:j+8+768],np.uint8).reshape(256,3)
C={}; INFO={}
for c in range(n):
    if not rooms[c] or rooms[c] not in loff: continue
    p=loff[rooms[c]]+offs[c]; t,z=blk(D,p)
    if t!=b'AKOS': continue
    B={a:(q+8,s-8) for a,q,s in kids(p+8,p+z)}
    if b'AKOF' not in B: continue
    pl=D[B[b'AKPL'][0]:B[b'AKPL'][0]+B[b'AKPL'][1]]; codec=struct.unpack('<H',D[B[b'AKHD'][0]+8:B[b'AKHD'][0]+10])[0]
    nc=len(pl); sh=3 if nc==32 else 2 if nc==64 else 4; mk=(1<<sh)-1
    INFO[c]=(rooms[c],nc,codec,B[b'AKOF'][1]//6)
    if codec==16: continue
    for m in range(B[b'AKOF'][1]//6):
        a,b=struct.unpack_from('<IH',D,B[b'AKOF'][0]+m*6); w,h=struct.unpack_from('<HH',D,B[b'AKCI'][0]+b)
        if not w or not h or w>400 or h>300: continue
        q=B[b'AKCD'][0]+a
        if codec==5:
            out=np.zeros((h,w),np.uint8)
            for y in range(h):
                z=struct.unpack('<H',D[q:q+2])[0]; e=q+2+z; q+=2; x=0
                while q<e and x<w:
                    v=D[q]; q+=1; l=(v>>1)+1
                    if v&1: out[y,x:x+l]=D[q]; q+=1
                    else: r=np.frombuffer(D[q:q+l],np.uint8)[:w-x]; out[y,x:x+len(r)]=r; q+=l
                    x+=l
                q=e
            C[(c,m)]=out; continue
        out=np.zeros(w*h,np.uint8); x=0
        while x<w*h:
            v=D[q]; q+=1; l=v&mk; v>>=sh
            if not l: l=D[q]; q+=1
            out[x:x+l]=v; x+=l
        C[(c,m)]=out.reshape(w,h).T
    INFO[c]=INFO[c]+(pl,)
pickle.dump((C,INFO,{r:palette(r) for r in set(rooms) if r in loff}),open('/home/claude/work/heads/cels.pkl','wb'))
from collections import Counter
print(len(C),Counter(v[2] for v in INFO.values()))
