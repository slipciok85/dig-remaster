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
        cc,k,t=max(c,key=lambda q:q[0]); g=soft(x0-4,y0-4,min(W-1,x1+14),min(W-1,y1+30),5); R.append(B*(1-g)+t*g); print(i,want,'drawing',k,'%.3f'%cc)
    R.append(shut); return [clean(r.clip(0,255).astype(np.uint8)) for r in R],eyes
def entry(S,eyes):
    d0=np.diff(S[0].astype(np.int16),axis=1,prepend=0).astype(np.uint8); o=[d0]+[(s.astype(np.int16)-S[0]).astype(np.uint8) for s in S[1:]]; z=zlib.compress(np.stack(o).tobytes(),9); return struct.pack('<3H4HI',W,W,len(S),*eyes,len(z))+z
def fit_(B,A,M,at,CR):
    "the piece with nose, mouth and jaw of one on the other"
    x0,y0,x1,y1=at[0]-62,at[1]-95,at[0]+34,at[1]+40; cut=B[y0:y1,x0:x1].copy(); O=np.float32([[1,0,x0],[0,1,y0],[0,0,1]]); N=(np.vstack([M,[0,0,1]])@O)[:2].astype(np.float32); cc,N=cv2.findTransformECC(cut,A,N,cv2.MOTION_AFFINE,CR,None,5); return cc,(np.vstack([N,[0,0,1]])@np.linalg.inv(O))[:2].astype(np.float32)
def spoken(i):
    "the same face without a helmet has all positions of the mouth: they are laid into this one, and nothing else of it changes"
    import sets
    b=open('/home/claude/work/testdata/memory.dat','rb').read(); n=struct.unpack('<I',b[4:8])[0]; at={k:(p,q) for k,p,q in struct.iter_unpack('<3I',b[8:8+12*n])}; p,q=at[300+i]; A=[cv2.resize(a[...,:3],(W,W),interpolation=cv2.INTER_AREA).astype(np.float32) for a in sets.parse(b[p:p+q])[0][:6]]
    z=np.load('/home/claude/work/drawn/faces/%02d.npz'%i); B=clean(z['base'].clip(0,255).astype(np.uint8)).astype(np.float32); shut=states(i)[0][3].astype(np.float32); eyes={16:(186,146,304,214),17:(186,146,310,214),18:(190,146,330,216)}[i]
    g=lambda c:cv2.GaussianBlur(cv2.cvtColor(c.clip(0,255).astype(np.uint8),cv2.COLOR_RGB2GRAY),(0,0),1.5); x0,y0,x1,y1=[int(v) for v in z['box']]; cx,cy=(x0+x1)/2,(y0+y1)/2
    m=np.zeros((W,W),np.uint8); cv2.ellipse(m,(int(cx)-12,int(cy)-42),(62,82),0,0,360,255,-1); best=(-1,None); gB,gA=g(B),g(A[0]); r=gA.shape[0]
    for s in np.arange(.50,1.0,.04): # roughly: the face as a pattern
        t=cv2.resize(gA,None,fx=s,fy=s); k=t.shape[0]; part=t[int(.16*k):int(.66*k),int(.36*k):int(.78*k)]; q=cv2.matchTemplate(gB,part,cv2.TM_CCOEFF_NORMED); _,c,_,l=cv2.minMaxLoc(q)
        if c>best[0]: best=(c,np.float32([[1/s,0,(-l[0]+int(.36*k))/s],[0,1/s,(-l[1]+int(.16*k))/s]]))
    CR=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,300,1e-7); cc,M=fit_(gB,gA,best[1],(int(cx),int(cy)),CR); print(i,'fits',round(best[0],3),round(cc,3),np.round(M,3).tolist())
    to=lambda a:cv2.warpAffine(a,M,(W,W),flags=cv2.INTER_AREA|cv2.WARP_INVERSE_MAP if 0 else cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE); T=[to(a) for a in A]; d=np.max([np.abs(T[k]-T[0]).max(2) for k in (1,2,4,5)],0)>28
    d=cv2.morphologyEx(d.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); yy,xx=np.mgrid[0:W,0:W]; d[(np.hypot((xx-cx)/60,(yy-cy)/50)>1)]=0; k_=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)); w=cv2.GaussianBlur(cv2.morphologyEx(cv2.dilate(d,k_),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(25,25))).astype(np.float32),(0,0),2.2)[...,None]
    lit=(w[...,0]>.3); gain=np.median(B[lit]/np.maximum(T[0][lit],8),0).clip(.8,1.25); print('   colours',gain.round(2)); S=[B]+[B*(1-w)+T[k]*gain*w for k in (1,2)]+[shut]+[B*(1-w)+T[k]*gain*w for k in (4,5)]
    return [a.clip(0,255).astype(np.uint8) for a in S],eyes
if __name__=='__main__':
    E={}; O=[]
    for i in (16,17,18): S,e=spoken(i); E[316+i]=entry(S,e); O.append(np.hstack(S))
    cv2.imwrite('/tmp/hel4.jpg',np.vstack(O)[...,::-1],[1,90]); p=8+12*len(E); h=b'DRM1'+struct.pack('<I',len(E))
    for k,b in E.items(): h+=struct.pack('<3I',k,p,len(b)); p+=len(b)
    open('/home/claude/work/testdata/memorynew.dat','wb').write(h+b''.join(E.values())); print('memorynew.dat',p)
    import sets
    for k,b in E.items(): S,e=sets.parse(b); assert len(S)==6 and S[0].shape==(W,W,3)
