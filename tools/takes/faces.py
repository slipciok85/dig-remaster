"""talking faces: python3 faces.py look | build
each of the portraits i (as in sets.py) gets a film: frames in the framing of the portrait, in its colours, as smooth as they get; how far the mouth is open in each"""
import sys; sys.path[:0]=['/home/claude/work/drawn']
import numpy as np,cv2,os
import sets,mid
from key import frames
from canon import distinct,look
FILM={**{i:('faces_crew',(i%3,i//3),(3,2)) for i in range(6)},**{6+i:('faces_coc',(i%3,i//3),(3,2)) for i in range(6)},12:('calls4',(0,0),(2,2)),13:('calls4',(1,0),(2,2)),14:('calls4',(0,1),(2,2)),15:('calls4',(1,1),(2,2)),**{16+i:('helmets3',(i,0),(3,1)) for i in range(3)}}
FILM.update({i:('faces_crew2',(i%3,i//3),(3,2)) for i in (0,2,3,5)})
_f={}
def cell(i):
    f,(x,y),(nx,ny)=FILM[i]
    if f not in _f: _f[f]=frames('/home/claude/work/drawn/eleven/%s.mp4'%f)
    F=_f[f]; h,w=F.shape[1]//ny,F.shape[2]//nx; return F[:,y*h:(y+1)*h,x*w:(x+1)*w]
def fit(a,b,M,m=None):
    g=lambda q:cv2.GaussianBlur(q.astype(np.float32)@np.float32((.3,.5,.2))/255,(0,0),1.5); 
    try: return cv2.findTransformECC(g(a),g(b),M.astype(np.float32),cv2.MOTION_AFFINE,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,200,1e-6),m,3)
    except cv2.error: return 0.,M
if __name__=='__main__' and sys.argv[1]=='look':
    O=[]
    for i in range(16):
        S,e=sets.load(i); a=S[0]; best=None
        for j in ([i] if i<12 else [12,13,14,15]):
            c=cell(j); w=a.shape[0]; k=c.shape[2]/w; cc,M=fit(a,c[0],np.float32([[k,0,0],[0,k,0]]))
            if best is None or cc>best[0]: best=(cc,j,M)
        cc,j,M=best; print(i,'is cell',j,'fits %.3f'%cc,np.round(M,3).tolist())
        t=cv2.warpAffine(cell(j)[0],M,(w,w),flags=cv2.INTER_AREA|cv2.WARP_INVERSE_MAP); O.append(np.hstack([cv2.resize(a,(200,200)),cv2.resize(t,(200,200))])[...,::-1])
    cv2.imwrite('/tmp/fl.jpg',np.vstack([np.hstack(O[k:k+4]) for k in range(0,16,4)]),[1,90])

W=376; HS,HX=462,3 # of the helmets: size and place in their film
def mouthbox(i):
    if i>=16: x,y=((237,250),(252,246),(254,255))[i-16]; x,y=(x*480/W+6-HX)*W/HS,y*480/HS; return x-36,y-28,x+36,y+30
    if i==9: return 146,156,206,220
    S,e=sets.load(i); d=np.abs(S[2].astype(np.int32)-S[0]).max(2)>26; d=cv2.morphologyEx(d.astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,2),np.uint8)); ys,xs=np.nonzero(d); k=W/S[0].shape[0]; return int(np.percentile(xs,2)*k)-12,int(np.percentile(ys,2)*k)-8,int(np.percentile(xs,98)*k)+12,int(np.percentile(ys,98)*k)+14
def base(i):
    "the portrait itself, W x W"
    if i<16: a=sets.load(i)[0][0]; return cv2.resize(a,(W,W),interpolation=cv2.INTER_CUBIC if a.shape[0]<W else cv2.INTER_AREA)
    a=cv2.imread('/home/claude/work/drawn/eleven/helmets.png')[...,::-1]; k=576/672; M=np.float32([[HS*k/W,0,((i-16)*512+HX+16)*k],[0,HS*k/W,0]]); return cv2.warpAffine(a,M,(W,W),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP)
def build(i):
    c=cell(i); B=base(i)
    if i<16: w=sets.load(i)[0][0].shape[0]; k=c.shape[2]/w; cc,M=fit(sets.load(i)[0][0],c[0],np.float32([[k,0,0],[0,k,0]])); M=M.copy(); M[:,:2]*=w/W
    else: M=np.float32([[HS/W,0,HX],[0,HS/W,0]]); cc=1
    P=[];still=None
    for n,f in enumerate(c):
        N=M
        if i>=16 and n: # the camera moved a little: the rim of the helmet stays where it is
            m=np.full(c[0].shape[:2],255,np.uint8); h,w_=m.shape; cv2.ellipse(m,(int(232),int(225)),(150,155),0,0,360,0,-1); m[480:]=0
            cc_,T=fit(c[0],f,still if still is not None else np.eye(2,3),m); still=T; N=(np.vstack([T,[0,0,1]])@np.vstack([M,[0,0,1]]))[:2].astype(np.float32)
        P.append(cv2.warpAffine(f,N,(W,W),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE))
    P=np.stack(P); x=P[0].reshape(-1,3).astype(np.float32); y=B.reshape(-1,3).astype(np.float32); ok=np.abs(x-y).max(1)<60; X=np.c_[x,np.ones(len(x))]; K=np.linalg.lstsq(X[ok],y[ok],rcond=None)[0]; P=np.stack([(q.reshape(-1,3).astype(np.float32)@K[:3]+K[3]).clip(0,255).reshape(q.shape) for q in P]); off=float(np.abs(P[0]-B).mean())
    # the drawings, and what lies between two of them
    R=[np.dstack([q.round().astype(np.uint8),np.full((W,W),255,np.uint8)]) for q in P]; I=distinct(np.stack(R)); I=sorted(set(I+[len(R)-1])); J=[];how=[]
    for n in range(len(R)):
        a=max(k for k in I if k<=n); b=min([k for k in I if k>n] or [a]); u=(n-a)/(b-a) if b>a else 0.
        if u==0: how.append(a)
        else: how.append((len(J),a if u<.5 else b)); J.append((R[a],R[b],float(u)))
    G=mid.between(J,1); sc=list(mid.score); D=[R[h] if not isinstance(h,tuple) else (G[h[0]] if sc[h[0]]<4200 else R[h[1]]) for h in how]; held=sum(1 for h in how if isinstance(h,tuple) and sc[h[0]]>=4200)
    # how far the mouth is open: what is dark or white where it was skin, every head put back to where it was in the beginning
    from scipy.ndimage import gaussian_filter1d as gf
    x0,y0,x1,y1=[int(round(v)) for v in mouthbox(i)]; m=np.zeros((W,W),np.uint8); cv2.ellipse(m,((x0+x1)//2-20,(y0+y1)//2-52),(100,96),0,0,360,255,-1); m[y0-4:y1+22,x0-8:x1+12]=0; T=np.eye(2,3,dtype=np.float32); q=[]; F=[]; TT=[]
    for d in D:
        cc_,N=fit(D[0][...,:3],d[...,:3],T,m); T=N if cc_>.85 else np.eye(2,3,dtype=np.float32); F.append(cc_); TT.append(T.copy()); q.append(cv2.warpAffine(d[...,:3],T,(W,W),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)[y0+3:y1+6,x0+4:x1-2])
    q=np.stack(q).astype(np.float32); L=q@np.float32((.3,.55,.15)); sat=q.max(3)-q.min(3); L0=np.median(L[[0,1,-1,-2]],0); thr=np.percentile(L0,30)*.62; dark=((L<thr)&(L0>thr*1.12)).sum((1,2)); white=((L>np.percentile(L0,80)*1.12)&(sat<70)&(L0<np.percentile(L0,80)*1.05)).sum((1,2)); v=(dark+white).astype(np.float32); v=v-np.median(v[[0,1,-1,-2]]); v=np.clip(v/max(12,np.percentile(v,93)),0,1.2); v=np.where(v<.05,0,v)
    np.savez('/tmp/mq%02d.npz'%i,q=q)
    np.savez('/home/claude/work/drawn/faces/%02d.npz'%i,D=np.stack(D)[...,:3],open=v.astype(np.float32),box=(x0,y0,x1,y1),base=B,M=np.stack(TT)); print(i,'%d frames, %d drawings, held %d, off by %.1f, shut in %d, heads fit %.2f'%(len(D),len(I),held,off,(v<.12).sum(),min(F)),flush=True)
if __name__=='__main__' and sys.argv[1]=='build':
    for i in ([int(q) for q in sys.argv[2:]] or range(19)): build(i)
