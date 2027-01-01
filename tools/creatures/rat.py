"""costume 54 (and what is missing of 183) out of the eighteen drawings of our own animal: python3 rat.py sheet out.jpg [54|183] [from to] | pack"""
import sys; sys.path[:0]=["/home/claude/work/rodent","/home/claude/work/beasts"]; MY=sys.argv[1:]; sys.argv=['x','202']
import numpy as np,cv2,pickle,struct,zlib,os
from scipy import ndimage as nd
from scipy.interpolate import splprep,splev
from dump import safe
from cos import palettes
G=8; Z=4; UNIT=22.7 # points of a drawing for one pixel of the game, at size 1
R=safe('/home/claude/work/rodent/rm_full'); ART={int(k):v for k,v in np.load('/home/claude/work/rodent/rats.npz').items()}
AX={1:((413,260),(84,99)),2:((394,252),(73,160)),3:((420,245),(69,160)),4:((285,325),(650,38)),5:((303,214),(624,459)),6:((520,69),(76,76)),7:((497,185),(92,40)),8:((310,124),(173,185)),9:((512,162),(76,70)),10:((298,431),(512,57)),11:((287,424),(211,64)),12:((229,408),(443,41)),13:((119,249),(119,43)),14:((310,173),(540,127)),15:((313,127),(54,157)),16:((474,144),(76,105)),17:((494,121),(73,113)),18:((520,151),(76,67))}
PAL={54:palettes(20)[1].astype(np.float32)}
def bare():
    "without their tails"
    for i,a in ART.items():
        m=a[...,3]>120; core=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(47,47)))>0; thin=m&~cv2.dilate(core.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))).astype(bool); l,n=nd.label(thin); r=np.float32(AX[i][0]); best=None
        for k,sl in enumerate(nd.find_objects(l),1):
            q=l[sl]==k; ys,xs=np.nonzero(q)
            if len(xs)<900: continue
            ys=ys+sl[0].start; xs=xs+sl[1].start; ext=np.hypot(xs.max()-xs.min(),ys.max()-ys.min()); d=np.hypot(xs-r[0],ys-r[1]).min()
            c=a[ys,xs,:3]/np.maximum(a[ys,xs,3:]/255.,.1); blue=float((c[:,2]-c[:,0]).mean())
            if d<(170 if i==11 else 60) and blue>8 and (best is None or ext>best[0]): best=(ext,k)
        if best:
            t=cv2.dilate((l==best[1]).astype(np.uint8),np.ones((7,7),np.uint8)); keep=cv2.dilate(core.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))); t=t*(1-keep); k_=1-cv2.GaussianBlur(t.astype(np.float32),(0,0),1.6); k_=np.where(t>0,0,k_); a=a*k_[...,None]; m2=(a[...,3]>90).astype(np.uint8); l2,n2=nd.label(m2); big=1+int(np.argmax(np.bincount(l2.ravel())[1:])); a=a*(cv2.dilate((l2==big).astype(np.uint8),np.ones((7,7),np.uint8))>0)[...,None]
        if i==14: a[:, 540:]=0
        c=a[...,:3]/np.maximum(a[...,3:]/255.,.05); ART[i]=a; BODY[i]=(a[...,3]/255.,(c[...,0]>c[...,2]+14).astype(np.float32))
BODY={}; bare()
SM={}
def turned(i,flip,deg,s,z=Z):
    "how much of the drawing there is in each point, how much of it is skin of its back, and the way there"
    key=(i,flip,round(deg,1),round(s,3),z)
    if key in SM: return SM[key]
    al,body=BODY[i]; h,w=al.shape; k=s*z/UNIT; M=np.vstack([cv2.getRotationMatrix2D((w/2,h/2),deg,k),[0,0,1]]); f=np.array([[-1,0,w-1],[0,1,0],[0,0,1.]]) if flip else np.eye(3); M=M@f; q=M@np.array([[0,0,1],[w,0,1],[0,h,1],[w,h,1.]]).T; M[0,2]-=q[0].min(); M[1,2]-=q[1].min(); W_,H_=int(np.ceil(np.ptp(q[0]))),int(np.ceil(np.ptp(q[1])))
    if (i,'s') not in SM: SM[i,'s']=[cv2.resize(x,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA) for x in (al.astype(np.float32),(al*body).astype(np.float32))]
    S_=M@np.diag([4.,4.,1.]); S_[:2,2]=(M@np.float64((1.5,1.5,1)))[:2]; g,b=[cv2.warpAffine(x,S_[:2],(W_,H_),flags=cv2.INTER_LINEAR if k*4>.6 else cv2.INTER_AREA) for x in SM[i,'s']]; ys,xs=np.nonzero(g>.15); x0,y0,x1,y1=xs.min(),ys.min(),xs.max()+1,ys.max()+1; M[0,2]-=x0; M[1,2]-=y0; SM[key]=(g[y0:y1,x0:x1],b[y0:y1,x0:x1],M); return SM[key]
def who(on):
    "each animal of a picture by itself"
    m=cv2.dilate(on.astype(np.uint8),np.ones((3,5),np.uint8)); n,l,st,ce=cv2.connectedComponentsWithStats(m,connectivity=8); o=[]
    for k in range(1,n):
        q=on&(l==k)
        if q.sum()<4: continue
        ys,xs=np.nonzero(q); o.append((int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1,int(q.sum())))
    return o
def classes(c,px,on): p=PAL[c][px]; body=(p[...,0]>p[...,2]+8)&on; return body,on&~body
def split(c,px,on,left=False):
    body,rest=classes(c,px,on); core=cv2.morphologyEx(np.pad(on,3).astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,2),np.uint8))[3:-3,3:-3]>0; tail=rest&~core; n,l,st,_=cv2.connectedComponentsWithStats(tail.astype(np.uint8),connectivity=8); keep=np.zeros_like(tail)
    if n>1:
        k=1+int(np.argmax(st[1:,4]) if not left else np.argmin(st[1:,0])); keep=l==k
        if keep.sum()<4: keep[:]=False
    return body,rest,keep,on&~keep
def tails(c,px,on,rear,head,far,cover,low):
    "the thin part that begins at the rear of the drawing: its pixels from there to the tip. cover: how much of the drawing is in each pixel"
    body,rest=classes(c,px,on); core=cv2.morphologyEx(np.pad(on,3).astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,2),np.uint8))[3:-3,3:-3]>0; thin=rest&~core&(cover<.5)
    if low: Y_=np.arange(len(on))[:,None]+.5; thin=thin&((Y_>rear[1]-low) if low>0 else (Y_<rear[1]-low))
    n,l,st,_=cv2.connectedComponentsWithStats(cv2.dilate(thin.astype(np.uint8),np.ones((3,3),np.uint8)),connectivity=8); best=None
    for k in range(1,n):
        P=np.argwhere((l==k)&thin)[:,::-1]+.5
        if len(P)<3: continue
        d=np.hypot(*(P-rear).T); a=P[d.argmin()]; ext=np.hypot(*(P-a).T).max(); near=d.min(); hd=np.hypot(*(P-head).T).min(); v=ext-1.2*near
        if near>far or ext<2.9 or (hd<near*.8 and near>4): continue
        if best is None or v>best[0]: best=(v,P,a)
    if best is None: return None
    P,a=best[1:]; left=[tuple(q) for q in P]; at=tuple(a); L=[at]; left.remove(at) # from one point to the next, always on
    tip=P[np.hypot(*(P-a).T).argmax()]
    import heapq
    D={at:0.}; pre={}; Q=[(0.,at)]; S=[tuple(q) for q in P]
    while Q:
        d,q=heapq.heappop(Q)
        if d>D[q]: continue
        for r in S:
            e=np.hypot(r[0]-q[0],r[1]-q[1])
            if 0<e<3.2 and d+e**1.6<D.get(r,1e9): D[r]=d+e**1.6; pre[r]=q; heapq.heappush(Q,(D[r],r))
    e=max(D,key=lambda q:D[q]); L=[e]
    while L[-1] in pre: L.append(pre[L[-1]])
    return [(x-.5,y-.5) for x,y in L[::-1]]
def way(tail,core):
    "the pixels of the tail from the body to its tip"
    P=[(int(x),int(y)) for y,x in zip(*np.nonzero(tail))]
    if len(P)<3: return None
    C=np.argwhere(core)[:,::-1]; d=lambda p:np.hypot(*(C-p).T).min() if len(C) else 0; s=min(P,key=d); S=set(P); D={s:0}; Q=[s]; pre={}
    while Q:
        p=Q.pop(0)
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                q=(p[0]+dx,p[1]+dy)
                if q in S and q not in D: D[q]=D[p]+np.hypot(dx,dy); pre[q]=p; Q.append(q)
    e=max(D,key=D.get); L=[e]
    while L[-1] in pre: L.append(pre[L[-1]])
    return L[::-1]
def fit(body,rest,free,cand,p,Z=Z):
    "cand: (drawing, mirrored, angle, size): the best places. free: points where something may be hidden"
    e=lambda m:np.kron(m.astype(np.float32),np.ones((Z,Z),np.float32)); T=cv2.GaussianBlur(e(body|rest),(0,0),Z*.4); Tb=cv2.GaussianBlur(e(body),(0,0),Z*.4); F=1-e(free); T=T*F; Tb=Tb*F; out=[]; n,nb=T.sum(),Tb.sum()
    for i,fl,deg,s in cand:
        g,b,M=turned(i,fl,deg,s,Z)
        if g.shape[0]>T.shape[0] or g.shape[1]>T.shape[1]: continue
        I=cv2.matchTemplate(T,g,cv2.TM_CCORR); J=cv2.matchTemplate(F,g,cv2.TM_CCORR); Ib=cv2.matchTemplate(Tb,b,cv2.TM_CCORR); Jb=cv2.matchTemplate(F,b,cv2.TM_CCORR); v=I/(n+J-I+1)+.8*Ib/(nb+Jb-Ib+1); _,top,_,(x,y)=cv2.minMaxLoc(v); out.append((float(top),i,fl,deg,s,x/Z-p,y/Z-p))
    out.sort(reverse=True); return out
def ringed(o,L,k,size,x0,y0):
    "a tail along these points (in pixels of the game), thick at the body and thin at its tip, with its rings"
    P=np.float32(L); keep=[0]+[i for i in range(1,len(P)) if np.hypot(*(P[i]-P[i-1]))>.3]; P=P[keep]
    if len(P)<4: return o,None
    t,_=splprep(P.T,s=len(P)*.16,k=3); u=np.linspace(0,1,400); x,y=map(np.array,splev(u,t)); C=np.stack([x,y],1); x,y=(x-x0)*k,(y-y0)*k; seg=np.r_[0,np.cumsum(np.hypot(np.diff(x),np.diff(y)))]/k; whole=seg[-1]; H,W=o.shape[:2]; S=2; m=np.zeros((H*S,W*S,4),np.float32); r=lambda f:(1.10*size*(1-f)**.75+.22)*k*.5
    for lay in (0,1,2):
        for i in range(0,400,2):
            f=seg[i]/max(whole,.1); q=r(f); ring=.5+.5*np.cos(seg[i]*2*np.pi/.66); col=np.float32((46,34,58)) if lay==0 else np.float32((88,84,124))*(1-.34*ring)+np.float32((136,140,182))*.34*ring if lay==1 else np.float32((168,176,208)); rad=q+.14*k if lay==0 else q if lay==1 else q*.32; cx,cy=x[i],y[i]-(q*.4 if lay==2 else 0)
            if lay==2 and ring<.4: continue
            cv2.circle(m,(int(round(cx*S*16)),int(round(cy*S*16))),int(round(rad*S*16)),(*[float(v) for v in col],255.),-1,cv2.LINE_AA,4)
    m=cv2.resize(m,(W,H),interpolation=cv2.INTER_AREA); return m+o*(1-m[...,3:]/255.),C
W={}    # (costume, picture, animal) -> (drawings, mirrored, angles, sizes)
HIDE={} # what stands before it: L R T B a side that is cut off, K the tusk
NOT=set(); LEFTS=set()
def w(c,I,k,arts,flips,degs,sizes,hide=''):
    for i in I:
        W[c,i,k]=(arts,flips if isinstance(flips,tuple) else (flips,),degs,sizes)
        if hide: HIDE[c,i,k]=hide
ANY=tuple(i for i in ART if i!=14)
SEAT=[(247.2,66.),(243.2,88.)] # the tusk before which nothing of it is seen: its middle, from above to below
def tusk(x,y): return np.abs(x-np.interp(y,[q[1] for q in SEAT],[q[0] for q in SEAT]))
DIM={}; TAIL=set(); NONE=set(); BACK=set(); LOW={} # BACK: drawn from the other end. LOW: its tail lies on the ground
OFF={54:(0,0)}
def free(c,n,k,x,y,h,w_,p):
    "points where something of it may be hidden: the frame has p pixels more on each side"
    F=np.zeros((h+2*p,w_+2*p),bool); s=HIDE.get((c,n,k),'')
    if 'L' in s: F[:,:p]=1
    if 'R' in s: F[:,p+w_:]=1
    if 'T' in s: F[:p]=1
    if 'B' in s: F[p+h:]=1
    if 'K' in s: Y,X=np.mgrid[:F.shape[0],:F.shape[1]]; F|=tusk(X+.5+x-p,Y+.5+y-p)<2.1
    return F
_f='/home/claude/work/rodent/ratfit.pkl'; FIT=pickle.load(open(_f,'rb')) if os.path.exists(_f) else {}
def places(c,n,k):
    an,x,y,px,on=R[c][n]; x0,y0,x1,y1,cnt=who(on)[k]; px,on=px[y0:y1,x0:x1],on[y0:y1,x0:x1]; body,rest,tail,core=split(c,px,on,(c,n,k) in LEFTS)
    if (c,n,k) in NOT or (body|rest)[core].sum()<4: tail=tail&False; core=on
    p=14; arts,flips,degs,sizes=W.get((c,n,k),(ANY,(0,1),range(-40,41,10),(.55,.65,.75,.85))); key=(tuple(arts),tuple(flips),tuple(degs),tuple(sizes),HIDE.get((c,n,k),''),(c,n,k) in NOT,cnt)
    if (c,n,k) in FIT and FIT[c,n,k][0]==key: return FIT[c,n,k][1]
    P=lambda m:np.pad(m,p); F=free(c,n,k,x+x0,y+y0,*on.shape,p); cand=[(i,f,d,s) for i in arts for f in flips for d in degs for s in sizes]
    if len(cand)>60: L=fit(P(body&core),P(rest&core),F,cand,p,2)[:7]; cand=sorted({(i,f,d+e,round(s+t,3)) for _,i,f,d,s,_,_ in L for e in (-5,0,5) for t in (-.05,0,.05)})
    L=fit(P(body&core),P(rest&core),F,cand,p); out=[]
    for q in L:
        if all(q[1:3]!=o[1:3] for o in out): out.append(q)
        if len(out)>=5: break
    FIT[c,n,k]=(key,out); return out
AT={}; REF={}
def one(c,n,k,which=0):
    "-> the picture of this animal: premultiplied, its corner in the room"
    an,x,y,px,on=R[c][n]; x0,y0,x1,y1,cnt=who(on)[k]; X0,Y0=x+x0,y+y0; px,on=px[y0:y1,x0:x1],on[y0:y1,x0:x1]
    if (c,n,k) in NONE or (c,n,k) in TAIL:
        p=8; h,w_=on.shape; o=np.zeros(((h+2*p)*G,(w_+2*p)*G,4),np.float32); q=(0,0,0,0,.7,0,0); curve=None
        if (c,n,k) in TAIL:
            P=np.argwhere(on)[:,::-1]; e=P[np.argmax(np.hypot(*(P-P.mean(0)).T))]; seed=np.zeros_like(on); seed[e[1],e[0]]=1; L=way(on&~seed,seed); L=[tuple(e)]+(L or [])
            if (c,n,k) in BACK: L=L[::-1]
            if len(L)>3: o,curve=ringed(o,[(X0+a_+.5,Y0+b_+.5) for a_,b_ in L],G,.62,X0-p,Y0-p)
        d=float((PAL[c][px[on]]@np.float32((.3,.55,.15))).mean())/REF.get(c,95.); d=DIM.get((c,n,k),min(1.,max(.45,d*1.2))); o[...,:3]*=d; AT[c,n,k]=(0,None,curve,(X0,Y0),q); return o,X0-p,Y0-p,0,q
    q=places(c,n,k)[which]
    v,i,fl,deg,s,ox,oy=q; g,b,M=turned(i,fl,deg,s); p=8; h,w_=on.shape; M=np.diag([G/Z,G/Z,1.])@M; M[0,2]+=(ox+p)*G; M[1,2]+=(oy+p)*G; H,Wd=(h+2*p)*G,(w_+2*p)*G
    # smaller in steps, or its lines break
    a=ART[i]; k_=s*G/UNIT; f=1
    while k_*f*2<=1.: f*=2
    if (i,f) not in SM: SM[i,f]=cv2.resize(a,(a.shape[1]//f,a.shape[0]//f),interpolation=cv2.INTER_AREA) if f>1 else a
    b=SM[i,f]; S_=M@np.diag([a.shape[1]/b.shape[1],a.shape[0]/b.shape[0],1.]); o=cv2.warpAffine(b,S_[:2],(Wd,H),flags=cv2.INTER_AREA if k_*f<.8 else cv2.INTER_LINEAR)
    F=free(c,n,k,X0,Y0,h,w_,p)
    if F.any(): m=cv2.GaussianBlur(np.kron(F.astype(np.float32),np.ones((G,G),np.float32)),(0,0),G*.22); o=o*(1-m)[...,None]
    A_=np.diag([1/G,1/G,1.])@M; A_[0,2]+=X0-p; A_[1,2]+=Y0-p; curve=None; r=(A_@np.float64((*AX[i][0],1)))[:2]; e=(A_@np.float64((*AX[i][1],1)))[:2]; cov=cv2.resize(o[...,3]/255.,(w_+2*p,h+2*p),interpolation=cv2.INTER_AREA)[p:-p,p:-p]; T=None if (c,n,k) in NOT else tails(c,px,on,r-(X0,Y0),e-(X0,Y0),16. if 'K' in HIDE.get((c,n,k),'') else 11.,cov,LOW.get((c,n,k),0))
    if T:
        inn=r+(e-r)*.06; L=[tuple(inn)]+[(X0+a_+.5,Y0+b_+.5) for a_,b_ in T]; 
        t,curve=ringed(np.zeros_like(o),L,G,s,X0-p,Y0-p)
        if F.any(): t=t*(1-m)[...,None]
        o=o+t*(1-o[...,3:]/255.) if i!=13 else t+o*(1-t[...,3:]/255.)
    # an animal in the shade is darker in the picture as well
    d=float((PAL[c][px[on]]@np.float32((.3,.55,.15))).mean())/REF.get(c,95.); d=min(1.,max(.45,d*1.06)); o[...,:3]*=d
    AT[c,n,k]=(i,A_,curve,(X0,Y0),q); return o,X0-p,Y0-p,v,q
def sheet(f,L,Kz=6,wide=1900,which=0):
    T=[]; bg=np.float32((90,60,92))
    for c,n in L:
        an,x,y,px,on=R[c][n]; P=PAL[c].astype(np.uint8)
        for k,(x0,y0,x1,y1,cnt) in enumerate(who(on)):
            o,X,Y,v,q=one(c,n,k,which); a=np.full((y1-y0+16,x1-x0+16,3),bg,np.uint8); a[8:-8,8:-8][on[y0:y1,x0:x1]]=P[px[y0:y1,x0:x1]][on[y0:y1,x0:x1]]; a=cv2.resize(a,None,fx=Kz,fy=Kz,interpolation=cv2.INTER_NEAREST)[4*Kz:-4*Kz,4*Kz:-4*Kz]; r=o[...,:3]+bg*(1-o[...,3:]/255.); r=cv2.resize(r,((x1-x0+16)*Kz,(y1-y0+16)*Kz),interpolation=cv2.INTER_AREA).clip(0,255).astype(np.uint8)[4*Kz:-4*Kz,4*Kz:-4*Kz]; t=np.vstack([a,r])[...,::-1].copy(); cv2.putText(t,'%d.%d'%(n,k),(1,10),0,.36,(0,255,255),1); cv2.putText(t,'%d%s %d %.2f'%(q[1],'f' if q[2] else '',q[3],q[4]),(1,t.shape[0]-3),0,.3,(200,255,200),1); T.append(t)
    rows=[]; r=[]; w_=0
    for t in T+[None]:
        if r and (t is None or w_+t.shape[1]>wide):
            h=max(z.shape[0] for z in r); z=np.hstack([np.pad(z,((0,h-z.shape[0]+4),(0,4),(0,0))) for z in r])[:,:wide]; rows.append(np.pad(z,((0,0),(0,wide-z.shape[1]),(0,0)))); r=[]; w_=0
        if t is not None: r.append(t); w_+=t.shape[1]+4
    im=np.vstack(rows); print(im.shape); cv2.imwrite(f,im,[1,88])
if os.path.exists('/home/claude/work/rodent/rattable.py'): exec(open('/home/claude/work/rodent/rattable.py').read())
if __name__=='__main__' and MY[:1]==['fit']:
    c=int(MY[1]); a,b=(int(MY[2]),int(MY[3])) if len(MY)>3 else (0,len(R[c]))
    for n in range(a,b):
        for k in range(len(who(R[c][n][4]))): q=places(c,n,k); print(n,k,[(round(z[0],2),*z[1:5]) for z in q[:3]],flush=True)
        pickle.dump(FIT,open(_f,'wb'))
if __name__=='__main__' and MY[:1]==['sheet']:
    c=int(MY[2]); a,b=(int(MY[3]),int(MY[4])) if len(MY)>4 else (0,len(R[c])); sheet(MY[1],[(c,n) for n in range(a,b)],which=int(MY[5]) if len(MY)>5 else 0); pickle.dump(FIT,open(_f,'wb'))
P64=(1<<64)-1
def key64(l):
    an,x,y,px,on=l; k=0x100000001B3; s=on.shape[1]+1
    for v in (on.shape[0]+1,x+1001,y+1001): s=(s*k+v)&P64
    for v,o in zip(px.ravel().tolist(),on.ravel().tolist()): s=(s*k+(v+2 if o else 1))&P64
    return s
def axis(c,n,k,plain_=False):
    "rear, and the way from there to the head, of this animal in the room"
    i,M,_,_,q=AT[c,n,k]; r,h=[(M@np.float64((*t,1)))[:2] for t in AX[1 if plain_ and i in (1,2,3) else i]]
    if plain_ and i in (1,2,3): r,h=[(M@np.float64((*t,1)))[:2] for t in (AX[i][0],(AX[i][0][0]-329,AX[i][0][1]-161))]
    d=h-r; return np.stack([d,np.float64((-d[1],d[0])),r],1)
def way_between(c,a,b,pairs):
    "how everything in picture a moves to where it is in picture b: one for every two pixels, in quarters of one"
    A_,B_=R[c][a],R[c][b]; m=5; x0,y0=min(A_[1],B_[1])-m,min(A_[2],B_[2])-m; x1=max(A_[1]+A_[4].shape[1],B_[1]+B_[4].shape[1])+m; y1=max(A_[2]+A_[4].shape[0],B_[2]+B_[4].shape[0])+m; x1+=(x1-x0)&1; y1+=(y1-y0)&1; gw,gh=(x1-x0)//2,(y1-y0)//2
    X,Y=np.meshgrid(x0+2*np.arange(gw)+1.,y0+2*np.arange(gh)+1.); F=np.zeros((gh,gw,2)); near=np.full((gh,gw),1e9); lost=np.zeros((gh,gw),bool)
    for i,j in pairs:
        ta,tb=AT[c,a,i][2],AT[c,b,j][2]; u0=None
        if AT[c,a,i][1] is not None and AT[c,b,j][1] is not None:
            both=AT[c,a,i][0] in (1,2,3) and AT[c,b,j][0] in (1,2,3); P_,Q_=axis(c,a,i,both),axis(c,b,j,both); Mid=(P_+Q_)/2
            if abs(np.linalg.det(Mid[:,:2]))>4: inv=np.linalg.inv(np.vstack([Mid,[0,0,1]])); u=np.einsum('ij,jhw->ihw',inv,np.stack([X,Y,np.ones_like(X)])); u[0]=u[0].clip(-.6,1.6); u[1]=u[1].clip(-.8,.8); mv=np.einsum('ij,jhw->ihw',Q_-P_,u); cc=Mid@np.float64((.5,0,1)); d=np.hypot(X-cc[0],Y-cc[1])/max(4,np.hypot(*Mid[:,0])); t=d<near; F[t]=np.stack([mv[0],mv[1]],-1)[t]; near=np.minimum(near,d); u0=u[0]
        if ta is not None and tb is not None:
            mid=(ta+tb)/2; vec=tb-ta; q=np.hypot(X[...,None]-mid[None,None,:,0],Y[...,None]-mid[None,None,:,1]); k=q.argmin(-1); out_=(np.abs(u0-.5)>.42) if u0 is not None else np.ones_like(X,bool); on_=(q.min(-1)<2.6)&out_; F[on_]=vec[k][on_]
            if np.hypot(*vec.T).max()>5.: # it whips round too far to be bent: it changes at half time
                for t_ in (ta,tb,mid): lost|=out_&(np.hypot(X[...,None]-t_[None,None,:,0],Y[...,None]-t_[None,None,:,1]).min(-1)<3.4)
    q=np.clip((F*4).round(),-127,127).astype(np.int8); d=lost.astype(np.int8); p=np.stack([q[...,0],q[...,1],d]); x=np.diff(p,axis=2,prepend=0); x[:,1:,0]=p[:,1:,0]-p[:,:-1,0]; return struct.pack('<hhBB',x0,y0,gw,gh)+zlib.compress(x.astype(np.int8).tobytes(),9)
def key32(c,px,on,x,y):
    m=0xffffffff; k=2166136261^c
    for v in (on.shape[1],on.shape[0],x+999,y+999): k=((k*16777619)&m)^v
    for v in np.where(on,px,0).ravel().tolist(): k=((k^v)*16777619)&m
    return k
if __name__=='__main__' and MY[:1]==['pack']:
    c=54; arts=[]; poses=[]; seen={}; mean=np.zeros(4); got=np.zeros(4)
    for n in range(len(R[c])):
        an,x,y,px,on=R[c][n]; parts=[]
        for k in range(len(who(on))):
            o,X,Y,v,q=one(c,n,k); q=o.clip(0,255).round().astype(np.uint8); ys,xs=np.nonzero(q[...,3]>2)
            if len(xs)<20: continue
            a0,b0,a1,b1=xs.min(),ys.min(),xs.max()+1,ys.max()+1; q=q[b0:b1,a0:a1]; t=q.tobytes()
            if t not in seen: z=zlib.compress(np.diff(q.transpose(2,0,1),axis=2,prepend=0).astype(np.uint8).tobytes(),9); seen[t]=len(arts); arts.append(struct.pack('<4I',q.shape[1],q.shape[0],1,len(z))+z)
            parts.append((seen[t],X+a0/G,Y+b0/G,0)); mean+=(*q[...,:3].reshape(-1,3).astype(float).sum(0),q[...,3].astype(float).sum()/255)
        e=PAL[c][px[on]].astype(float); got+=(*e.sum(0),len(e))
        if not parts: z=zlib.compress(np.zeros((4,2,2),np.uint8).tobytes(),9); parts=[(len(arts),x+on.shape[1]/2,y+on.shape[0]/2,0)]; arts.append(struct.pack('<4I',2,2,1,len(z))+z) # no more than a few points of it: nothing
        poses.append((c,on.shape[1],on.shape[0],x,y,G,parts,key32(c,px,on,x,y)))
    gain=(got[:3]/got[3])/(mean[:3]/mean[3])*1.2; print('painted',np.round(mean[:3]/mean[3]),'in the game',np.round(got[:3]/got[3]),'gain',np.round(gain,2)); plain=(PAL[c]/np.maximum(gain,.05)).clip(0,255).round().astype(np.uint8).tobytes()
    ways={}
    def put(a,b):
        A_,B_=[(k,np.float64(AT[c,n,k][3])) for n in (a,) for k in range(8) if (c,n,k) in AT],[(k,np.float64(AT[c,n,k][3])) for n in (b,) for k in range(8) if (c,n,k) in AT]; pairs=[]
        for k,p in A_:
            t=min(B_,key=lambda q:np.hypot(*(q[1]-p)),default=None)
            if t and np.hypot(*(t[1]-p))<26 and all(j!=t[0] for _,j in pairs): pairs.append((k,t[0]))
        if pairs: ways[key64(R[c][a]),key64(R[c][b])]=way_between(c,a,b,pairs)
    for a in range(len(R[c])-1):
        if R[c][a][0]==R[c][a+1][0]: put(a,a+1)
    for I in (range(17,40),range(60,73),range(90,107)):
        for a in I:
            for b in I:
                if a!=b and b!=a+1: put(a,b)
    pickle.dump(dict(arts=arts,poses=poses,plain={54:plain},ways=ways),open('/home/claude/work/rodent/rodent.pkl','wb')); pickle.dump(FIT,open(_f,'wb')); print(len(arts),'paintings %.2f MB'%(sum(map(len,arts))/1e6),len(poses),'pictures',len(ways),'ways %.0f KB'%(sum(map(len,ways.values()))/1e3))
