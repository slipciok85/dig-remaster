import sys; sys.argv=['x','202']
from cel import *
import cv2
s=open('/home/claude/work/bodies/pack2.py').read()
R=[]
for c in range(n):
    if not rooms[c] or rooms[c] not in loff or offs[c]==0xffffffff: continue
    a=loff[rooms[c]]+offs[c]
    if D[a:a+4]!=b'AKOS': continue
    try: f=[q for q in frames(c) if q[0].sum()>12]; pal=palettes(rooms[c])[0]
    except Exception as e: continue
    if not f: continue
    e=t=sk=al=0
    for on,idx in f[::max(1,len(f)//12)]:
        b=on[:,1:]&on[:,:-1]; e+=(b&(idx[:,1:]==idx[:,:-1])).sum(); t+=b.sum(); u=idx[on]; al+=on.sum(); sk+=((u>=213)&(u<=215)|(u>=236)&(u<=238)|(u>=193)&(u<=199)).sum()
    f.sort(key=lambda q:-q[0].sum()); R.append((c,rooms[c],len(f),e/max(t,1),sk/al,pal,f))
import pickle; pickle.dump([r[:5] for r in R],open('/tmp/flat.pkl','wb'))
print(len(R)); P=[r for r in R if r[4]<.12 and r[3]>.3]; print(len(P))
T=[]
for c,r,k,e,sk,pal,f in P:
    C=np.full((130,300,3),(70,80,110),np.uint8)
    for j,(on,idx) in enumerate([f[0],f[len(f)//2]]):
        z=min(148/on.shape[1],110/on.shape[0],3); g=cv2.resize(np.where(on[...,None],pal[idx],np.uint8([70,80,110])).astype(np.uint8),None,fx=z,fy=z,interpolation=cv2.INTER_AREA if z<1 else cv2.INTER_NEAREST); C[:g.shape[0],j*150:j*150+g.shape[1]]=g
    cv2.putText(C,f'{c} r{r} n{k} {e:.2f}',(2,126),0,.42,(255,255,0),1); T.append(C)
for p in range(0,len(T),60):
    q=T[p:p+60]; q+=[np.zeros_like(q[0])]*(-len(q)%6); cv2.imwrite(f'/tmp/sut/fl{p//60}.jpg',np.vstack([np.hstack(q[i:i+6]) for i in range(0,len(q),6)])[...,::-1]); print(p//60)
