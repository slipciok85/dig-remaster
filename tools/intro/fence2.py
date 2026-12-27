"the shot through the wire, from the painting 278 on: land and wire laid over each other"
import fence as FN
from fence import *
XF,XL=pickle.load(open('/tmp/fence.pkl','rb')); REF=300; s=2.2; H3=lambda M_:np.vstack([M_,[0,0,1]]).astype(np.float64); Cv=np.float32([[1/s,0,-160],[0,1/s,-100]])
def calmway(X):
    fr=sorted(X); Y=np.stack([X[i].ravel() for i in fr]).astype(np.float64); n=len(fr); D3=np.diff(np.eye(n),3,axis=0); Z=np.linalg.solve(np.eye(n)+40*D3.T@D3,Y); print('moved by',np.abs((Z-Y)[:,[2,5]]).max(0).round(2))
    def f(t): t=np.clip(t-fr[0],0,n-1); j=int(np.clip(np.floor(t)-1,0,n-4)); u=t-j; return sum(np.prod([(u-m)/(l-m) for m in range(4) if m!=l])*Z[j+l] for l in range(4)).reshape(2,3)
    return f
WF,WL=calmway(XF),calmway(XL); SC=np.diag([W/w,H/h,1.]); 
def lines_():
    A=np.load('/tmp/wire.npy').astype(np.float32); A=np.clip(A/.32,0,1.2); best=np.zeros_like(A); sm=bl(A,1.0)
    for th in list(range(22,64,3))+list(range(117,160,3)):
        t=np.deg2rad(th); L=13; k=np.zeros((61,61),np.float32); yy,xx=np.mgrid[-30:31,-30:31]; u=xx*np.cos(t)+yy*np.sin(t); v=-xx*np.sin(t)+yy*np.cos(t); g=np.exp(-(u/9.)**2); c=g*np.exp(-(v/1.7)**2); e=g*(np.exp(-((v-7)/2.)**2)+np.exp(-((v+7)/2.)**2)); c/=c.sum(); e/=e.sum(); r=cv2.filter2D(sm,-1,c)-.9*cv2.filter2D(sm,-1,e); best=np.maximum(best,r)
    big=bl(cv2.dilate(best,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(41,41))),8); return np.clip(best/np.maximum(big,.20),0,1)
def web():
    "knots and wires: from knot to knot along what the pictures show; where they show nothing, straight on"
    N=lines_(); Hh,Ww=N.shape; at1=lambda A,x,y:A[int(np.clip(y,0,Hh-1)),int(np.clip(x,0,Ww-1))]; ea,eb=np.float32([82,78]),np.float32([82,-74]); k=np.zeros((81,81),np.float32)
    for e in (ea,eb): cv2.line(k,tuple(int(v) for v in 40-e*.42),tuple(int(v) for v in 40+e*.42),1.,2)
    k=bl(k,3.); k-=k.mean(); k/=np.abs(k).sum()/2; Sx=cv2.filter2D(bl(N,1.5),-1,k)
    y0,x0=np.unravel_index(np.argmax(Sx[250:700,150:1000]),(450,850)); P={(0,0):(np.float32([x0+150,y0+250]),1.)}; todo=[(0,0)]; seen=set(todo); out=lambda p:-120<p[0]<Ww+120 and -330<p[1]<Hh+160
    import heapq; Hq=[(0.,(0,0))]
    def guess(q): # from the knots around it
        m,n=q; g=[]
        for dm in range(-2,3):
            for dn in range(-2,3):
                if (m+dm,n+dn) in P and (dm or dn): g.append(((m+dm,n+dn),P[m+dm,n+dn][0],P[m+dm,n+dn][1]/(dm*dm+dn*dn)))
        A=np.float64([[1,c[0]-m,c[1]-n] for c,_,_ in g]); w_=np.float64([v+1e-3 for _,_,v in g]); Y=np.float64([p for _,p,_ in g])-0; pri=np.vstack([[0,1,0],[0,0,1]]); Yp=np.vstack([ea,eb]); AA=np.vstack([A*w_[:,None],pri*.35]); YY_=np.vstack([Y*w_[:,None],Yp*.35]); return np.linalg.lstsq(AA,YY_,rcond=None)[0][0]
    while Hq:
        _,(m,n)=heapq.heappop(Hq)
        for q in ((m+1,n),(m-1,n),(m,n+1),(m,n-1)):
            if q in P: continue
            p=guess(q)
            if not out(p): continue
            x,y=int(p[0]),int(p[1]); R_=17; b_=(-1e9,p)
            if 20<x<Ww-20 and 20<y<Hh-20:
                X_,Y_=np.meshgrid(np.arange(max(0,x-R_),min(Ww,x+R_+1)),np.arange(max(0,y-R_),min(Hh,y+R_+1))); v=Sx[Y_,X_]-((X_-p[0])**2+(Y_-p[1])**2)/R_**2*.12; j=np.argmax(v); b_=(Sx[Y_,X_].ravel()[j],np.float32([X_.ravel()[j],Y_.ravel()[j]]))
            sure=float(np.clip((b_[0]-.12)/.25,0,1)); P[q]=(p*(1-sure)+b_[1]*sure,sure+.02); heapq.heappush(Hq,(-sure,q))
    W2=[]
    for (m,n),(p,_) in P.items():
        for q in ((m+1,n),(m,n+1)):
            if q not in P: continue
            r=P[q][0]; d=r-p; L=float(np.hypot(*d)); 
            if L<40 or L>190: continue
            u=d/L; v=np.float32([-u[1],u[0]]); K_=int(L/5); T_=np.linspace(0,1,K_+1); off=np.arange(-11,12); px=p[0]+T_[:,None]*d[0]+off[None]*v[0]; py=p[1]+T_[:,None]*d[1]+off[None]*v[1]; E=1-cv2.remap(bl(N,1.2),px.astype(np.float32),py.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)+.004*off[None]**2*.5
            E[0]=E[-1]=np.abs(off)*5.; D2=E[0].copy(); B_=[]; Z=.10*(off[:,None]-off[None])**2
            for i in range(1,K_+1): c=D2[None]+Z; j=c.argmin(1); B_.append(j); D2=c.min(1)+E[i]
            j=int(D2.argmin()); o=[j]
            for bb in B_[::-1]: j=int(bb[j]); o.append(j)
            o=off[np.array(o[::-1])].astype(np.float32); o=np.convolve(np.pad(o,2,'edge'),[.1,.24,.32,.24,.1],'valid'); W2.append(np.stack([p[0]+T_*d[0]+o*v[0],p[1]+T_*d[1]+o*v[1]],1).astype(np.float32))
    return P,W2
KN,WR=web(); print('knots',len(KN),'wires',len(WR))
def wire_at(t):
    A=(SC@H3(WF(t).reshape(2,3))@H3(Cv))[:2].astype(np.float32); z=float(np.sqrt(abs(np.linalg.det(A[:,:2])))); m=np.zeros((H,W),np.uint8); wd=2.1+2.1*z; f=lambda p:np.c_[p,np.ones(len(p))]@A.T; S2=2; m=np.zeros((H*S2,W*S2),np.uint8)
    for q in WR:
        g=f(q)*S2
        if g[:,0].max()<-20 or g[:,1].max()<-20 or g[:,0].min()>W*S2+20 or g[:,1].min()>H*S2+20: continue
        cv2.polylines(m,[np.int32(np.round(g*16))],False,255,max(1,int(round(wd*S2))),cv2.LINE_AA,4)
    for p,_ in KN.values(): g=f(p[None])[0]*S2; cv2.circle(m,tuple(int(v*16) for v in g),int(wd*S2*.78*16),255,-1,cv2.LINE_AA,4) if -50<g[0]<W*S2+50 and -50<g[1]<H*S2+50 else None
    return bl(cv2.resize(m,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)/255,.7)
def board(t): # what is left of the sign, at the top on the left
    A=(SC@H3(WF(t)))[:2]; p=np.float32([[-900,-900],[101,-900],[101,-79.5],[-900,-79.5]]); q=np.c_[p,np.ones(4)]@A.T; m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[np.int32(np.clip(q,-3000,3000)*16)],255,cv2.LINE_AA,4); return m.astype(np.float32)/255
KEYS=[278,303,315,327,351]; BG={}; PK={}
MK={}
for k in KEYS:
    PK[k]=painted(k); a=np.maximum(wire_at(k),board(k)); g=PK[k].max(2); bh=cv2.morphologyEx(g,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(27,27)))-g.astype(np.int32); el=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n)); core=cv2.dilate(a,el(5))>.4; near=cv2.dilate(a,el(23))>.4; MK[k]=cv2.dilate(((bh>9)&near|core).astype(np.uint8),el(5))
for k in KEYS:
    q=PK[k].astype(np.float32); left=MK[k].copy()
    for j in sorted(KEYS,key=lambda j:abs(j-k)):
        if j==k: continue
        A=(SC@H3(WL(k))@np.linalg.inv(H3(WL(j)))@np.linalg.inv(SC))[:2]; f=lambda a,**z:cv2.warpAffine(a,A,(W,H),flags=cv2.INTER_LINEAR,**z); free=(f((1-MK[j]).astype(np.float32))>.98)&(left>0); v=f(PK[j]).astype(np.float32); ok=(1-MK[k]).astype(np.float32)*(f((1-MK[j]).astype(np.float32))>.98); d=bl((q-v)*ok[...,None],14)/(bl(ok,14)+1e-3)[...,None]; q[free]=(v+d)[free]; left[free]=0
    print(k,'still to fill',round(left.mean(),4)); q=cv2.inpaint(q.clip(0,255).astype(np.uint8),left,5,cv2.INPAINT_TELEA).astype(np.float32); lo=cv2.resize(q,(w,h),interpolation=cv2.INTER_AREA); cl=lambda z:np.dstack([cv2.morphologyEx(z[...,c],cv2.MORPH_CLOSE,E9) for c in range(3)]); m=1-board(k); m=cv2.resize(m,(w,h)); d=(cl(O[k])-cl(lo))*m[...,None]; q+=cv2.resize(bl(d,30)/(bl(m,30)+.05)[...,None],(W,H)); BG[k]=q
def look(t):
    lo=[k for k in KEYS if k<=t][-1]; hi=[k for k in KEYS if k>t][:1]; C=np.zeros((H,W,3),np.float32); T_=np.zeros((H,W),np.float32)+1e-6; back_=[k for k in KEYS if k<lo][-1:]
    for k,r in [(lo,1.)]+([(hi[0],st((t-lo)/(hi[0]-lo),.3,.7))] if hi else [])+[(k,1e-3) for k in back_]:
        A=(SC@H3(WL(t))@np.linalg.inv(H3(WL(k)))@np.linalg.inv(SC))[:2]; f=lambda a,m=cv2.INTER_LINEAR,**z:cv2.warpAffine(a,A,(W,H),flags=m,**z); inn=f(np.clip(np.minimum(np.minimum(Xb,W-1-Xb),np.minimum(Yb,H-1-Yb))/40.,0,1)); 
        if k==lo and hi: r=1-st((t-lo)/(hi[0]-lo),.3,.7); r=max(r,2e-3)
        C+=(r*inn)[...,None]*f(BG[k],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); T_+=r*inn
    C/=T_[...,None]; b=board(t)[...,None]
    if b.max()>0: A=(SC@H3(WF(t))@np.linalg.inv(H3(WF(278)))@np.linalg.inv(SC))[:2]; C=C*(1-b)+cv2.warpAffine(PK[278],A,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)*b
    a=wire_at(t)[...,None]*.93*(1-b); return C*(1-a)+np.float32((9,12,6))*a
if __name__=='__main__':
    if len(sys.argv)>1:
        v=cv2.VideoCapture('part2/01_0278.mp4') ; f='part2/01b_0278'; p=writer(f)
        for n in range(2*(352-278)):
            t=278+n/2; q=look(min(t,351))
            if t<287: r=st(t,278,287); q=q*r+v.read()[1].astype(np.float32)*(1-r)
            p.stdin.write(q.clip(0,255).astype(np.uint8).tobytes())
        done(p,f)
    else:
        R=[]
        for t in (279,284,290,297,303,309,320,345): q=np.vstack([cv2.resize(pic(MV,t),(960,720),interpolation=0),cv2.resize(look(t).clip(0,255).astype(np.uint8),(960,720),interpolation=3)]); cv2.putText(q,str(t),(5,30),0,1,(0,255,255),2); R.append(q)
        cv2.imwrite('/tmp/a.jpg',np.vstack([np.hstack(R[:4]),np.hstack(R[4:])]),[1,90])
