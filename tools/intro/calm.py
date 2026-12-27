"""the movement of a shot without its trembling: a net over every painting, whose knots go smooth ways through the whole shot and keep
together with their neighbours unless they plainly go apart (the shuttle before the stars)"""
from render import *
import render
D=8; GX,GY=np.meshgrid(np.arange(D/2-D,w+D,D),np.arange(D/2-D,h+D,D)); G0=np.dstack([GX,GY]).astype(np.float32); gh,gw=GX.shape
at=lambda a,x,y:cv2.remap(a,x.astype(np.float32),y.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def ways(T,k,fr):
    "where every knot of painting k is in every picture, and how sure that is"
    n=len(fr); P=np.zeros((n,gh,gw,2),np.float32); C=np.zeros((n,gh,gw),np.float32); g=gray(T.S[k]).astype(np.float32); tx=bl(np.hypot(cv2.Sobel(g,cv2.CV_32F,1,0),cv2.Sobel(g,cv2.CV_32F,0,1)),5); tex=np.clip(at(tx,GX,GY)/14,.02,1)
    c=fr.index(k) if k in fr else (0 if k<fr[0] else n-1); order=[r for r in (range(c,n),range(c-1,-1,-1))]
    for r in order:
        q=G0.copy() if k in fr else None; v=np.zeros_like(G0); last=None
        for a in r:
            f=T.F.get((k,fr[a]))
            if f is None: P[a]=q if q is not None else G0; continue
            if q is None: # far from the key: turn the way round by trying
                q=G0.copy()
                for _ in range(40): q=.5*q+.5*(G0-at(f,q[...,0],q[...,1]))
            else: q=q+v
            b=None
            for s in (q,q-v):
                z=s.copy()
                for _ in range(14): z=.4*z+.6*(G0-at(f,z[...,0],z[...,1]))
                e=np.hypot(*np.moveaxis(z+at(f,z[...,0],z[...,1])-G0,2,0))
                if b is None: b,be=z,e
                else: m=e<be-.3; b[m]=z[m]; be=np.where(m,e,be)
            er=T.error(k,fr[a],f)+torn(f); into=(b[...,0]>2)&(b[...,1]>2)&(b[...,0]<w-3)&(b[...,1]<h-3)
            C[a]=tex*into*np.exp(-np.clip(be-.4,0,20)/.8)*np.exp(-np.clip(at(er,b[...,0],b[...,1])-6,0,90)/9)
            P[a]=b; q=b; v=(b-last)*.8 if last is not None else v; last=b
    inn=(GX>=0)&(GY>=0)&(GX<w)&(GY<h); C*=inn; return P,C+1e-5
def d2(a,x): return np.take(a,range(2,a.shape[x]),x)+np.take(a,range(0,a.shape[x]-2),x)-2*np.take(a,range(1,a.shape[x]-1),x)
def d2t(r,x,n):
    s=list(r.shape); s[x]=n; o=np.zeros(s,np.float32); i=[slice(None)]*r.ndim
    for off,k in ((2,1.),(0,1.),(1,-2.)): i[x]=slice(off,off+r.shape[x]); o[tuple(i)]+=k*r
    return o
def calm(P,C,lt=6.,ls=2.5,rounds=5,its=60):
    "the calmest ways that still agree with what was seen"
    n=len(P); X=P.copy(); wd=C.copy(); ax=[0,1,2] if n>2 else [1,2]; lam={0:lt,1:ls,2:ls}; still=np.zeros_like(P)
    # where nothing was seen the neighbours decide
    for r in range(rounds):
        L={}
        for x in ax:
            q=np.hypot(*np.moveaxis(d2(X,x),3,0)); L[x]=(lam[x]/(1+(q/(1.2 if x else 2.0))**2))[...,None] if r else np.full(q.shape+(1,),lam[x],np.float32)
        W_=(C/(1+(np.hypot(*np.moveaxis(X-P,3,0))/1.5)**2))[...,None] if r else C[...,None]
        A=lambda v:W_*v+sum(d2t(L[x]*d2(v,x),x,v.shape[x]) for x in ax)+1e-6*v
        dg=W_+1e-6+sum(d2t2(L[x],x,X.shape[x]) for x in ax); b=W_*P+1e-6*X
        g=b-A(X); z=g/dg; p=z.copy(); rz=(g*z).sum()
        for _ in range(its):
            Ap=A(p); al=rz/((p*Ap).sum()+1e-20); X=X+al*p; g=g-al*Ap; z=g/dg; r2=(g*z).sum()
            if r2<1e-6*max(rz,1e-9): break
            p=z+(r2/rz)*p; rz=r2
    # what does not move does not move at all
    m=np.median(np.hypot(*np.moveaxis(X-G0,3,0)),0); q=np.quantile(np.hypot(*np.moveaxis(X-G0,3,0)),.9,0); s=bl(((q<.8)).astype(np.float32),.8)[None,...,None]; return X*(1-s)+(G0[None])*s
def d2t2(l,x,n):
    s=list(l.shape); s[x]=n; o=np.zeros(s,np.float32); i=[slice(None)]*l.ndim
    for off,k in ((2,1.),(0,1.),(1,4.)): i[x]=slice(off,off+l.shape[x]); o[tuple(i)]+=k*l
    return o
def back(Xi,f0):
    "from the picture to the painting: the net turned round, starting from the way that was seen"
    d=Xi-G0; M=np.float32([[1/D,0,-(D/2-D)/D],[0,1/D,-(D/2-D)/D]])
    def dis(p): u=(p[...,0]-(D/2-D))/D; v=(p[...,1]-(D/2-D))/D; return cv2.remap(d,u.astype(np.float32),v.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    J=[np.gradient(d[...,c],D,axis=a) for c in (0,1) for a in (1,0)]; J=np.dstack(J).astype(np.float32)
    x=np.dstack([XX,YY]); best=None
    for start in (x+f0, x-dis(x)):
        p=start.astype(np.float32)
        for _ in range(12):
            e=p+dis(p)-x; u=(p[...,0]-(D/2-D))/D; v=(p[...,1]-(D/2-D))/D; j=cv2.remap(J,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); a,b,c,g=1+j[...,0],j[...,1],j[...,2],1+j[...,3]; det=a*g-b*c; det=np.where(np.abs(det)<.15,.15*np.where(det<0,-1,1),det)
            s=np.dstack([(g*e[...,0]-b*e[...,1])/det,(-c*e[...,0]+a*e[...,1])/det]); s*=np.minimum(1,12/(np.hypot(s[...,0],s[...,1])+1e-6))[...,None]; p=(p-s).astype(np.float32)
        r=np.hypot(*np.moveaxis(p+dis(p)-x,2,0))
        if best is None: best,br=p,r
        else: m=r<br-.3; best[m]=p[m]; br=np.where(m,r,br)
    return best-x,br
def settle(T,a,b,verbose=False):
    "puts the calm ways into the shot, and those of the moments between"
    T.G={}; T.H={}
    for k in T.ks:
        fr=[i for i in range(min(a,k),max(b+1,k+1)) if (k,i) in T.F]
        if len(fr)<3: continue
        P,C=ways(T,k,fr); X=calm(P,C)
        if verbose: print(k,'ways changed by',np.round([np.average(np.hypot(*np.moveaxis(X-P,3,0)),weights=C)],2),flush=True)
        for n,i in enumerate(fr):
            if not a-1<=i<=b: continue
            T.G[k,i]=X[n]; f=T.F[k,i]; g,r=back(X[n],f); 
            # where the net cannot say it, what was seen stays; also where the net clearly fits worse
            e0,e1=bl(T.error(k,i,f),3),bl(T.error(k,i,g),3); m=np.maximum(np.clip((r-1)/1.5,0,1),np.clip((e1-e0-7)/8,0,1)); m=bl(m.astype(np.float32),3)[...,None]; T.H[k,i]=g*(1-m)+f*m
            if n+1<len(fr) and i<b:
                if 0<n and n+2<len(fr): Y=(9*(X[n]+X[n+1])-X[n-1]-X[n+2])/16
                else: Y=(X[n]+X[n+1])/2
                g2,r2=back(Y,g); T.H[k,i+.5]=g2,m[...,0]
    for (k,i),v in list(T.H.items()):
        if isinstance(v,tuple):
            g2,m=v; f=(T.F[k,int(i)]+T.F[k,int(i)+1])/2; m=np.maximum(m,1e-6)[...,None]; T.H[k,i]=g2*(1-m)+f*m
import scipy.ndimage as nd
def even(A,s=1.8,gate=None):
    "a row of small pictures without flicker; a true jump stays"
    n=len(A); o=np.zeros_like(A); t=np.zeros(A.shape[:3]+(1,),np.float32)
    for d in range(-4,5):
        a=slice(max(0,-d),min(n,n-d)); b=slice(max(0,d),min(n,n+d)); q=np.exp(-.5*(d/s)**2); z=A[b]; ww=q*np.exp(-(np.abs(nd.uniform_filter(z-A[a],(0,3,3,0))).max(-1,keepdims=True)/gate)**2) if gate else np.full(z.shape[:3]+(1,),q,np.float32); o[a]+=ww*z; t[a]+=ww
    return o/t
def shade(T,P):
    "for every painting and picture: how badly it fits and how its light differs, on the net, without flicker"
    T.e={}; T.l={}; T.fr={}
    for k in T.ks:
        fr=[i for i in T.S if (k,i) in T.G]
        if not fr or P[k] is None: continue
        lo=cv2.resize(P[k],(w,h),interpolation=cv2.INTER_AREA).astype(np.float32); base=at(bl(lo,3.5),GX,GY); tr=np.clip(trust(T.name,k,P[k])-14,0,60)*.9; E=[];L_=[]
        for i in fr:
            q=T.G[k,i]; f=T.H[k,i]; e=T.error(k,i,f)+torn(f)*.6; E.append(at(e.astype(np.float32),q[...,0],q[...,1])+at(tr.astype(np.float32),GX,GY)); s=at(bl(T.S[i].astype(np.float32),3.5),q[...,0],q[...,1]); L_.append(s-base)
        E=even(np.stack(E)[...,None],2.2)[...,0]; L_=even(np.stack(L_),1.8,14.)
        for n,i in enumerate(fr): T.e[k,i]=cv2.blur(E[n],(3,3)); T.l[k,i]=L_[n]
        T.fr[k]=fr
Yb,Xb=np.mgrid[0:H,0:W].astype(np.float32)
def netat(a,f): # a value on the net of the painting, seen in the picture
    px=(XX+f[...,0]-(D/2-D))/D; py=(YY+f[...,1]-(D/2-D))/D; return cv2.remap(a.astype(np.float32),px.astype(np.float32),py.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def between(T,i,s0):
    "the moment between two old pictures: both moved half the way"
    f=bl(T.d.calc(T.E[i],T.E[i+1],None),2.); r=bl(T.d.calc(T.E[i+1],T.E[i],None),2.); s1=soft(T.name,i+1,T.S[i+1].astype(np.float32)); F=lambda q,c:cv2.remap(q,Xb+cv2.resize(c[...,0],(W,H))*(W/w)*.5,Yb+cv2.resize(c[...,1],(W,H))*(H/h)*.5,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    g=np.clip(1-(np.abs(warp(T.S[i],r*.5).astype(np.float32)-warp(T.S[i+1],f*.5)).max(2)-25)/40,0,1); g=cv2.resize(bl(g.astype(np.float32),2),(W,H))[...,None]*.5; return F(s0,r)*(1-g)+F(s1,f)*g
def compose2(T,P,t,mem={}):
    i=int(t); u=t-i; A=[]
    for k in T.fr:
        if (k,i) not in T.e or (u and ((k,i+1) not in T.e or (k,t) not in T.H)): continue
        f=T.H[k,t]; v=lambda S:S[k,i]*(1-u)+S[k,i+1]*u if u else S[k,i]
        m=((XX+f[...,0]<-3)|(YY+f[...,1]<-3)|(XX+f[...,0]>w+2)|(YY+f[...,1]>h+2)).astype(np.float32); A.append((abs(t-k),k,f,netat(v(T.e),f)+bl(m,3)*80,netat(v(T.l),f)))
    if not A: return None,None
    A.sort(key=lambda q:q[0]); A=A[:2]
    if len(A)==2 and A[0][0]+A[1][0]>0: s_=A[0][0]/(A[0][0]+A[1][0]); s_=np.clip((s_-.36)/.14*.5,0,.5); ww=[1-s_,s_]
    else: ww=[1.]
    out=np.zeros((H,W,3),np.float32); tot=np.zeros((H,W,1),np.float32)
    for (d,k,f,e,l),q in zip(A,ww):
        c=(max(q,.003)*np.exp(-np.clip(e-6,0,90)/8)+1e-5).astype(np.float32); c=cv2.resize(bl(c,3),(W,H))[...,None]
        o=cv2.remap(P[k],Xb+cv2.resize(f[...,0],(W,H))*(W/w),Yb+cv2.resize(f[...,1],(W,H))*(H/h),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(np.float32); out+=c*(o+cv2.resize(l,(W,H))); tot+=c
    out/=tot; old=T.S[i].astype(np.float32) if not u else (T.S[i].astype(np.float32)*(1-u)+T.S[i+1]*u)
    lo=cv2.resize(out,(w,h),interpolation=cv2.INTER_AREA); g=(old.mean()+.4)/(lo.mean()+.4)
    if g<.85: out*=g
    lo=cv2.resize(out,(w,h),interpolation=cv2.INTER_AREA); r=old-lo; wide=bl(r,9.); near=bl(r,2.2); m=np.clip((np.abs(near-wide).max(2)-13)/14,0,1); m=bl(m.astype(np.float32),2.2)[...,None]; out+=cv2.resize(wide*(1-m)*.5+near*m,(W,H),interpolation=cv2.INTER_CUBIC)
    lo=cv2.resize(out,(w,h),interpolation=cv2.INTER_AREA); K9=np.ones((9,9),np.uint8); hi=bl(cv2.dilate(old,K9)*1.13+6,2); low=bl(cv2.erode(old,K9)*.84-9,2); out=np.minimum(out,cv2.resize(hi,(W,H))); out=np.maximum(out,cv2.resize(low,(W,H)))
    bad=np.min([q[3] for q in A],0); d=np.abs(bl(lo,1.2)-bl(old,1.2)).max(2); d=cv2.dilate(d.astype(np.float32),np.ones((3,3))); b=np.maximum(np.clip((d-28)/20,0,1),np.clip((bad-30)/18,0,1)).astype(np.float32); b=bl(b,2.2)
    p=mem.get('b'); 
    if p is not None and mem.get('t')==t-.5: b=np.maximum(b,p*.6)
    mem['b']=b; mem['t']=t
    if b.max()>.03: B=cv2.resize(b,(W,H))[...,None]; s=soft(T.name,i,T.S[i].astype(np.float32)); s=s if not u else between(T,i,s); out=out*(1-B)+s*B
    return out.clip(0,255).astype(np.uint8),b
def using(n,x,y):
    name,a,b,ks=PLAN[n]; near=[k for k in ks if x<=k<=y]; lo=[k for k in ks if k<x][-1:]; hi=[k for k in ks if k>y][:1]; use=sorted(set((lo if not any(k<=x for k in near) else [])+near+(hi if not any(k>=y for k in near) else []))); s,e=min(use+[x]),max(use+[y-1])+1; return name,use,s,max(min(max(e,y+1),max(b,s+1)),max(use)+1)
def film2(n,only=None,D_='part2'):
    os.makedirs(D_,exist_ok=True); b=PLAN[n][2]; P={}
    for x,y in pieces(n):
        if n==0: x=max(x,100)
        if x>=y or (only and x not in only): continue
        f=f'{D_}/{n:02}_{x:04}'
        if os.path.exists(f+'.mp4') or os.path.exists(f+'.lock'): continue
        open(f+'.lock','w').close(); name,use,s,e=using(n,x,y); T=Track(name,use,s,e); settle(T,x,min(y,e-1))
        for k in list(P):
            if k not in use: del P[k]
        for k in use:
            if k not in P: P[k]=painted(('p%d'%k) if name=='pigout' else k)
        shade(T,P); p=writer(f); same=0; last=None
        for i in range(x,y):
            q,_=compose2(T,P,float(i)); 
            if q is None: q,_=compose(T,P,i)
            z,_=compose2(T,P,i+.5) if i+1<min(b,e) else (None,None); same+=z is None; p.stdin.write(q.tobytes()); p.stdin.write((q if z is None else z).tobytes())
        done(p,f); os.remove(f+'.lock'); print(n,x,y,'halves missing',same,flush=True)
if __name__=='__main__':
    for a in sys.argv[1:]:
        n,_,o=a.partition(':'); film2(int(n),[int(v) for v in o.split(',')] if o else None)
