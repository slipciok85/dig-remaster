"the layers put together: see pig3.py for the ways"
from pig3 import *
XA,XB=pickle.load(open('/tmp/pigtrack.pkl','rb'))
WIN={'A':[(7,0,8.5),(14,8.5,17),(20,17,31.4),(34,31.4,38.2),(41,38.2,45),(48,45,60)],'B':[(34,0,38.2),(41,38.2,41.7),(48,41.7,51.4),(55,51.4,57.8),(61,57.8,80)]}
def smoothway(X,k,polys,lim,extra=None,lam=25.):
    "three points of the body over time; what was seen badly counts little"
    c=np.clip(np.float32(polys[k]),0,[W,H])/[W/w,H/h]; lo,hi=c.min(0),c.max(0); R3=np.float32([[lo[0],lo[1]],[hi[0],lo[1]],[lo[0],hi[1]]]); R1=np.c_[R3,np.ones(3)]
    fr=[i for (kk,i) in X if kk==k and X[kk,i][1]<lim]; a=k; 
    while a-1 in fr: a-=1
    b=k
    while b+1 in fr: b+=1
    if extra: a=min(a,min(extra)); b=max(b,max(extra))
    a0,b0=a-4,b+4; n=b0-a0+1; Y=np.zeros((n,6)); w_=np.zeros(n)
    for i in range(a,b+1):
        if extra and i in extra: Y[i-a0]=(R1@extra[i].T).ravel(); w_[i-a0]=.5; continue
        if (k,i) not in X: continue
        A,e=X[k,i]; Y[i-a0]=(R1@A.T).ravel(); w_[i-a0]=200 if i==k else np.exp(-(e/12.)**2)+.02
    D3=np.diff(np.eye(n),3,axis=0); Z=np.linalg.solve(np.diag(w_)+lam*D3.T@D3/6+1e-9*np.eye(n),w_[:,None]*Y); inv=np.linalg.inv(R1)
    def at_(t):
        t=np.clip(t,a0,b0); j=int(np.clip(np.floor(t)-1,a0,b0-3))-a0; u=t-a0-j; q=[np.prod([(u-m)/(l-m) for m in range(4) if m!=l]) for l in range(4)]; return (inv@(sum(q[l]*Z[j+l] for l in range(4)).reshape(3,2))).T.astype(np.float32)
    print(k,'from',a,'to',b,'moved by',np.round(np.abs(Z-Y)[w_>.05].mean(),2)); return at_
FAR={48:[(-4000,-4000),(4000,-1340),(1450,897),(1230,1090),(-1200,3222)],55:[(-4000,-4000),(4000,-1800),(1450,236),(380,1090),(-1200,2351)],61:[(-4000,-4000),(3000,-1638),(968,-10),(-10,774),(-1200,1728)]}
def full(A): # low-size way -> full size
    q=A.copy(); s=np.float32([W/w,H/h]); q[:,:2]=(A[:,:2]*s[:,None])/s[None,:]; q[:,2]=A[:,2]*s; return q
INSIDE=np.clip(np.minimum(np.minimum(Xb,W-1-Xb),np.minimum(Yb,H-1-Yb))/34.,0,1)
class Body:
    def __init__(s,X,polys,win,lim=26.,extra={}):
        s.win=win; s.w={k:smoothway(X,k,polys,lim,extra.get(k)) for k,_,_ in win}; s.m={k:poly(polys[k]) for k,_,_ in win}; s.p=polys; s.l={}
        for k,a,b in win:
            fr=[i for i in range(max(0,int(a)-3),min(75,int(b)+4))]; m=(cv2.resize(s.m[k],(w,h),interpolation=cv2.INTER_AREA)>.95); m=cv2.erode(m.astype(np.uint8),np.ones((9,9))).astype(np.float32); lo=cv2.resize(C0 if k==34 and polys is BOX else P[k],(w,h),interpolation=cv2.INTER_AREA); base=bl(lo*m[...,None],5)/(bl(m,5)+.02)[...,None]; LL=[]
            for i in fr:
                A=s.w[k](i); v=lambda a,f=cv2.INTER_LINEAR:cv2.warpAffine(a,A,(w,h),flags=f|cv2.WARP_INVERSE_MAP); o=v(np.ones((h,w),np.float32)); ok=m*(o>.99); z=lambda c_:bl(c_*ok[...,None],5)/(bl(ok,5)+1e-3)[...,None]; sure=np.clip(bl(ok,5)*2.5,0,1)[...,None]; n_,o_=z(v(S[i]))+7,z(lo)+7; q=n_/o_; g1=n_.mean(2,keepdims=True)/o_.mean(2,keepdims=True); q=np.clip(.85*g1+.15*q,.4,1.8); q=np.exp(np.log(q)*sure); LL.append(at(q,GX,GY))
            LL=even(np.stack(LL),2.0,.5)
            for i,q in zip(fr,LL): s.l[k,i]=q
    def __call__(s,t):
        i=int(t); u=t-i; C=np.zeros((H,W,3),np.float32); a=np.zeros((H,W),np.float32); T_=np.full((H,W),1e-9,np.float32); J=[]; X_=.2 if s.p is BOX else .6
        for n,(k,x,y) in enumerate(s.win):
            r=min(st(t,x-X_,x+X_) if n else 1.,1-st(t,y-X_,y+X_) if n+1<len(s.win) else 1.); near=max(x-t,t-y,0); J.append((k,r if r>0 else 0.,near))
        for k,r,near in J:
            if r<=0 and near>13: continue
            if (k,i) not in s.l and near>0: # its light is known only near its own time
                il=min((j for kk,j in s.l if kk==k),key=lambda j:abs(j-t)); l=s.l[k,il]
            else: l=s.l[k,i]*(1-u)+s.l.get((k,i+1),s.l[k,i])*u
            if s.p is BOX and near>2.2: continue
            if near>13: continue
            A=full(s.w[k](t)) if not (k==34 and s.p is BOX and t<=36) else np.float32([[1,0,0],[0,1,0]]); v=lambda q,f=cv2.INTER_LINEAR,**z:cv2.warpAffine(q,A,(W,H),flags=f,**z); far=k in (55,61) and s.p is BOX
            # which point of the painting is seen where: for the light
            iA=cv2.invertAffineTransform(A); px=iA[0,0]*Xb+iA[0,1]*Yb+iA[0,2]; py=iA[1,0]*Xb+iA[1,1]*Yb+iA[1,2]; q=np.dstack([cv2.remap(l[...,c].astype(np.float32),((px*w/W-(D/2-D))/D).astype(np.float32),((py*h/H-(D/2-D))/D).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) for c in range(3)])
            inn=np.clip(np.minimum(np.minimum(px,W-1-px),np.minimum(py,H-1-py))/34.,0,1).astype(np.float32); inn=np.ones_like(inn) if s.p is BOX and k==34 and t<=36 else inn; inn=inn*poly(np.c_[np.float32(FAR[48]),np.ones(5)]@A.T) if k==48 and s.p is BOX else inn; inn=inn*np.clip((px*.55+py-190)/60,0,1).astype(np.float32) if k==55 and s.p is BOX and t<55.4 else inn; g=(r+((.06 if k==48 and t>50 or k==55 and t>57 else 2e-4) if s.p is BOX else 2e-3)*np.exp(-near*.3))*inn+((3e-3 if k==55 and t>=55.4 else 1e-5)*(r>0) if far else 0)
            q=1+(q-1)*float(st(t,36.,37.5)) if k==34 and s.p is BOX else q; col=v(C0 if k==34 and s.p is BOX else P[k],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)*q; pts=np.float32(FAR[k] if far else s.p[k]); m=poly(np.c_[pts,np.ones(len(pts))]@A.T); C+=(g*m)[...,None]*col; a+=g*m; T_+=g
        if s.p is BOX and 38<t<54.6 or s.p is BOX and 57.7<t<63: # what lies between two paintings only: from the old picture
            f=soft('pigout',i,S[i]); g=5e-3; kk=[q_[0] for q_ in s.win if q_[1]<=t<q_[2]][0]; mm=np.ones((H,W),np.float32) if kk not in (55,61) else poly(np.c_[np.float32(FAR[kk]),np.ones(5)]@full(s.w[kk](t)).T); own=poly(np.c_[np.float32(s.p[kk]),np.ones(len(s.p[kk]))]@full(s.w[kk](t)).T) if kk==48 else None; C+=(g*mm)[...,None]*f; a+=g*mm; T_+=g
        # where no painting reaches, the outermost of the nearest one goes on
        C,a=C/T_[...,None],a/T_
        if s.p is BOX and t>=57.8: e=poly(np.c_[np.float32(FAR[61]),np.ones(5)]@full(s.w[61](t)).T); C=C*np.clip(e/(a+1e-4),0,1)[...,None]; a=e # one straight edge
        return C,a
def build():
    A=Body(XA,ARM,WIN['A'],34.); 
    ex={41:{},34:{}}
    # the container hangs on the arm: its first steps are those of the arm
    a41={i:XA[41,i][0] for i in (36,37,38)}; ref=XB[41,39][0]; r39=XA[41,39][0]
    for i in (36,37,38): d=a41[i].copy(); d[:,2]+=ref[:,2]-r39[:,2]; q=ref.copy(); c=np.float32([1000/W*w,800/H*h,1]); q[:,2]+=(a41[i]@c-r39@c); ex[41][i]=q
    a34={i:XA[34,i][0] for i in (38,39)}
    for i in (38,39): q=np.float32([[1,0,0],[0,1,0]]); q[:,2]=a34[i]@c-c[:2]; ex[34][i]=q
    XB2={q:v for q,v in XB.items() if not (q[0]==41 and q[1]<39) and not (q[0]==34 and q[1]>37) and not (q[0]==61 and q[1]>66)}
    return A,Body(XB2,BOX,WIN['B'],29.,ex)
def one(t,A,B):
    o=BAY.copy(); 
    if .5<t<53: C,a=A(t); o=o*(1-a[...,None])+C
    if t<71: C,a=B(t); o=o*(1-a[...,None])+C
    return o.clip(0,255).astype(np.uint8)
if __name__=='__main__':
    A,B=build()
    if len(sys.argv)>1:
        p=writer('part2/14_0000')
        for n in range(152): p.stdin.write(one(n/2,A,B).tobytes())
        done(p,'part2/14_0000')
    else:
        I=[52,52.5,53,53.5,54,57,57.5,58,59,59.5]; R=[]
        for t in I: v=one(t,A,B); q=np.vstack([cv2.resize(pic(M,int(t)),(640,480),interpolation=0),cv2.resize(v,(640,480),interpolation=3)]); cv2.putText(q,str(t),(5,30),0,1,(0,255,255),2); R.append(q)
        cv2.imwrite('/tmp/a.jpg',np.vstack([np.hstack(R[k:k+5]) for k in range(0,10,5)]),[1,90])
