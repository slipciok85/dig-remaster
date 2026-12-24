import sys; sys.path.insert(0,'/tmp')
from sdall import *
R=load(); P=pals(); L=read(); d0=open('/home/claude/src/scummvm/dists/engine-data/sides.dat','rb').read()[:12]
out=[]
for r in L:
    k,w,h,re,z=r
    if k==56:
        v=planes(r).astype(np.uint8).copy(); idx=v[0]; pal=P[56].astype(int); s=idx[:,re:]
        # wall above: thin upright lines go, what is beside them comes in
        for y in range(0,86):
            c=pal[s[y]]; 
            for i in range(14,64):
                a=c[max(0,i-7):i+8]; m=np.median(a,0)
                if np.abs(c[i]-m).sum()>42:
                    q=[j for j in range(max(8,i-9),min(64,i+10)) if np.abs(c[j]-m).sum()<26]
                    if q: s[y,i]=idx[y,re+min(q,key=lambda j:(abs(j-i),j))]
        for y in range(0,80):
            for i in range(45,64): s[y,i]=s[y,88-i]
        c=s.copy()
        for y in range(66,200):
            m=np.interp(y,(80,120,150,195),(.07,.0,-.10,-.10))
            for i in range(38,64): s[y,i]=c[int(np.clip(round(y+2*(i-37)*m),60,199)),74-i]
        idx[:,re:]=s; q=np.diff(v.astype(np.int16),axis=2,prepend=0).astype(np.uint8); z=zlib.compress(q.tobytes(),9); r=(k,w,h,re,z)
        o,im=picture(r,R,P); cv2.imwrite('/tmp/sp/z.jpg',cv2.resize(np.hstack([im[:,-90:-2],o[:,re:]])[...,::-1],None,fx=5,fy=5,interpolation=0))
    out.append(struct.pack('<iiiI',r[0],r[1],r[2],len(r[4]))+r[4])
open(sys.argv[1],'wb').write(d0+b''.join(out))
