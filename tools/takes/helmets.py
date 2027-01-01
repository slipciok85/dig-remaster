"""python3 helmets.py   the portraits in helmets as single pictures (mouth shut, half open, open, eyes shut), from their own film, for memorynew.dat"""
import sys; sys.path[:0]=['/home/claude/work/drawn']
import numpy as np,cv2,struct,zlib
from faces import fit
W=376
def soft(x0,y0,x1,y1,r):
    m=np.zeros((W,W),np.float32); cv2.ellipse(m,((x0+x1)//2,(y0+y1)//2),((x1-x0)//2,(y1-y0)//2),0,0,360,1,-1); return cv2.GaussianBlur(m,(0,0),r)[...,None]
def clean(B):
    "the dark line between two pictures of the sheet"
    B=B.copy(); l=0
    while B[:,l].mean()<9: l+=1
    if l: l+=2; B=cv2.resize(B[:,l:],(W,W),interpolation=cv2.INTER_CUBIC)
    t=0
    while B[t].mean()<9: t+=1
    if t: B[:t+1]=B[t+1]
    return B
def states(i):
    z=np.load('/home/claude/work/drawn/faces/%02d.npz'%i); D,o,B=z['D'],z['open'],z['base']; head=np.zeros((W,W),np.uint8); cv2.ellipse(head,(240,190),(75,85),0,0,360,255,-1)
    def at(k,hole):
        m=head.copy(); x0,y0,x1,y1=hole; m[y0:y1,x0:x1]=0; cc,M=fit(B,D[k],np.eye(2,3,dtype=np.float32),m); return cc,cv2.warpAffine(D[k],M,(W,W),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
    eyes={16:(186,146,304,214),17:(186,146,310,214),18:(190,146,330,216)}[i]; e=at({16:108,17:110,18:109}[i],eyes)[1]; m=soft(*eyes,4); shut=B*(1-m)+e*m
    R=[B]
    x0,y0,x1,y1=[int(v) for v in z['box']]; hole=(x0-6,y0-6,min(W,x1+12),min(W,y1+40))
    for want in (.45,.9):
        c=[]
        for k in np.argsort(abs(o-want))[:14]:
            cc,t=at(int(k),hole); c.append((cc-abs(o[k]-want)*.1,int(k),t))
        cc,k,t=max(c,key=lambda q:q[0]); R.append(D[k].astype(np.float32)); print(i,want,'drawing',k,'%.3f'%cc)
    R.append(shut); return [clean(r.clip(0,255).astype(np.uint8)) for r in R],eyes
def entry(S,eyes):
    d0=np.diff(S[0].astype(np.int16),axis=1,prepend=0).astype(np.uint8); o=[d0]+[(s.astype(np.int16)-S[0]).astype(np.uint8) for s in S[1:]]; z=zlib.compress(np.stack(o).tobytes(),9); return struct.pack('<3H4HI',W,W,len(S),*eyes,len(z))+z
if __name__=='__main__':
    E={}; O=[]
    for i in (16,17,18): S,e=states(i); E[316+i]=entry(S,e); O.append(np.hstack(S))
    cv2.imwrite('/tmp/hel4.jpg',np.vstack(O)[...,::-1],[1,90]); p=8+12*len(E); h=b'DRM1'+struct.pack('<I',len(E))
    for k,b in E.items(): h+=struct.pack('<3I',k,p,len(b)); p+=len(b)
    open('/home/claude/work/testdata/memorynew.dat','wb').write(h+b''.join(E.values())); print('memorynew.dat',p)
    import sets
    for k,b in E.items(): S,e=sets.parse(b); assert len(S)==4 and S[0].shape==(W,W,3)
