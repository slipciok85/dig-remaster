"the slanted views: the way he walks is seen from an angle. Layers are cut from paintings by outlines given in slant_cfg.py"
from rig import *
from gait import gait_,body as whole_
sys.path.insert(0,'/home/claude/work/flex')
def P0(p): return np.array(p,np.float64)+PAD
_q={}
def src(i):
    if i not in _q: _q[i]=np.pad(art(i),((PAD,PAD),(PAD,PAD),(0,0)))
    return _q[i]
def fit_(q,sh):
    o=np.zeros(sh+(4,),np.float32); h,w=min(sh[0],q.shape[0]),min(sh[1],q.shape[1]); o[:h,:w]=q[:h,:w]; return o
def piece(cfg,sh):
    "one layer: painting, outline, what is to be smoothed away, where the edge is soft, where it needs a line"
    q=fit_(src(cfg['from']),sh); m=mask(spline(P0(cfg['outline']),closed=True,n=8) if cfg.get('round',1) else P0(cfg['outline']),sh); 
    if 'fill' in cfg: # goes on where something else lies over it
        for name,col in cfg['fill']:
            f=mask(P0(name),sh)>127; c=plain(q); good=(q[...,3]>200)&~f&(np.abs(c-np.float32(col)).max(2)<cfg.get('tol',60)); good=cv2.erode(good.astype(np.uint8),np.ones((5,5),np.uint8)).astype(np.float32); n=cv2.GaussianBlur(c*good[...,None],(0,0),9); d=cv2.GaussianBlur(good,(0,0),9); k=np.clip(d*8,0,1)[...,None]; g=n/np.maximum(d,1e-5)[...,None]*k+np.float32(col)*(1-k); s=np.clip(cv2.GaussianBlur(f.astype(np.float32),(0,0),cfg.get('fillsoft',1.2))*2-(1. if 'fillsoft' in cfg else 0.),0,1)[...,None]*f[...,None]; a=np.where(f,255,q[...,3]).astype(np.float32); c=c*(1-s)+g*s; q=np.dstack([c*(a/255)[...,None],a]).astype(np.float32)
    a=np.minimum(q[...,3],m.astype(np.float32)); q=np.dstack([plain(q)*(a/255)[...,None],a]).astype(np.float32)
    for l in cfg.get('lines',()): # painted anew where the edge is a new one
        e=np.zeros((sh[0]*2,sh[1]*2),np.uint8); cv2.polylines(e,[np.round(spline(P0(l),8)*32+8).astype(np.int32)],False,255,int(cfg.get('line',3.4)*2),cv2.LINE_AA,4); e=cv2.resize(e,(sh[1],sh[0]),interpolation=cv2.INTER_AREA).astype(np.float32); e=np.minimum(e,q[...,3])/255
        if cfg.get('taper'): p0=P0(l)[0]; yy,xx=np.mgrid[:sh[0],:sh[1]]; e=e*np.clip(np.hypot(xx-p0[0],yy-p0[1])/cfg['taper'],0,1).astype(np.float32)
        c=plain(q)*(1-e[...,None])+np.float32((8,6,12))*e[...,None]; q=np.dstack([c*(q[...,3:]/255),q[...,3]]).astype(np.float32)
    if 'soft' in cfg: # this side of the edge fades
        s=cv2.GaussianBlur(mask(P0(cfg['soft']),sh).astype(np.float32)/255,(0,0),cfg.get('softness',5)); a=q[...,3]*(1-s); q=np.dstack([plain(q)*(a/255)[...,None],a]).astype(np.float32)
    return q
def trousers(q,cfg):
    "above the hem of the shirt a leg is nothing but cloth of the trousers"
    hem=max(p[1] for p in cfg['body']['outline'] if p[1]<300)+PAD+7; c=plain(q); a=q[...,3]>60; bad=a&((c[...,0]<78)|(c[...,2]>c[...,0]*.62)); bad[hem:]=False; bad=cv2.dilate(bad.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)&a; bad[hem+3:]=False
    good=a&~bad&(c[...,0]>150)&(c[...,2]<60); 
    if not bad.any() or not good.any(): return q
    ix=nd.distance_transform_edt(~good,return_distances=False,return_indices=True); f=c[ix[0],ix[1]]; f=cv2.GaussianBlur(f,(0,0),5); w=cv2.GaussianBlur(bad.astype(np.float32),(0,0),1.)[...,None]; w=np.where(bad[...,None],1.,w); c=c*(1-w)+f*w; return np.dstack([c*(q[...,3:]/255),q[...,3]]).astype(np.float32)
def waist(F,N,B,side=0,mid=0,notch=False):
    "where shirt and trousers meet nothing sticks out, and the far thigh goes on from the belly without a corner"
    ys=np.where((B[...,3]>127).any(1))[0]
    if not len(ys): return F,N
    hem=ys[-1]; el=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n)); y0,y1=max(0,hem-70),min(F.shape[0],hem+(210 if notch else 130)); f,n,b=(z[y0:y1].copy() for z in (F,N,B)); Y=np.arange(y0,y1)[:,None]-hem; U=(np.max([f[...,3],n[...,3],b[...,3]],0)>127).astype(np.uint8)
    # the hem, column by column; beyond the shirt it goes on as it is at the edge
    bb=b[...,3]>127; R=np.arange(y0,y1); low=np.where(bb.any(0),bb.shape[0]-1-np.argmax(bb[::-1],0),-1); near_=low>hem-y0-34; xs=np.where(near_)[0]
    if len(xs)>30:
        xa,xb=xs[0]+9,xs[-1]-9; line=low.astype(np.float32); line[:xa]=low[xa:xa+6].mean(); line[xb+1:]=low[xb-5:xb+1].mean(); line=cv2.GaussianBlur(line[None],(0,0),3)[0]; yy=np.arange(y1-y0)[:,None]; out=np.ones(U.shape[1],bool); out[xa:xb+1]=False; k=np.where(out[None],np.clip(yy-line[None]+3,0,1),1); f*=k[...,None]; n*=k[...,None]; U=(np.max([f[...,3],n[...,3],b[...,3]],0)>127).astype(np.uint8)
    if side: # the far leg leads: behind the near one nothing of it is seen
        xx=np.arange(U.shape[1])[None]; g=np.clip(1-n[...,3]/255,0,1); hide=np.clip((mid-xx)*side/6,0,1)*np.clip((122-Y)/10,0,1); f*=(1-hide)[...,None]; U=(np.max([f[...,3],n[...,3],b[...,3]],0)>127).astype(np.uint8)
    # corners of the hips are round
    op=cv2.morphologyEx(U,cv2.MORPH_OPEN,el(29)); k=np.clip(cv2.GaussianBlur(op.astype(np.float32),(0,0),1.1)*2-.5,0,1); w=np.clip((88-Y)/16,0,1); k=1-w*(1-k)
    if notch: o2=cv2.morphologyEx(np.pad(U,60),cv2.MORPH_OPEN,el(45))[60:-60,60:-60]; g=np.clip(cv2.GaussianBlur(o2.astype(np.float32),(0,0),1.1)*2-.5,0,1); xx=np.arange(U.shape[1])[None]; w=np.clip((84-Y)/8,0,1)*np.clip((Y+24)/10,0,1)*(xx<mid); k=np.minimum(k,1-w*(1-g))
    f*=k[...,None]; n*=k[...,None]
    U=(np.max([f[...,3],n[...,3],b[...,3]],0)>127).astype(np.uint8); cl=cv2.morphologyEx(np.pad(U,60),cv2.MORPH_CLOSE,el(71 if notch else 61))[60:-60,60:-60]; yy=np.arange(y1-y0)[:,None]; ln_=line[None] if len(xs)>30 else hem-y0; add=(cl>0)&(U==0)&(yy>ln_+34)&(Y<(126 if notch else 85)); XX=np.arange(U.shape[1])[None]
    if side: add&=((XX-mid)*side>0)&~np.maximum.accumulate(f[...,3]>127,0) # never below the thigh
    elif notch: on=U>0; lft=np.where(on.any(1),on.argmax(1),10**6)[:,None]; add&=(XX<lft)&(XX<mid); nc,lc=cv2.connectedComponents(add.astype(np.uint8)); bad=np.unique(lc[np.broadcast_to(Y>=124,lc.shape)&add]); add&=~np.isin(lc,bad) # the hollow below the seat, not the one behind the knee
    else: add&=False
    if add.any() and (f[...,3]>250).any():
        good=cv2.erode((f[...,3]>250).astype(np.uint8),el(9))>0; c=plain(f); good&=(c[...,0]>90)&(c[...,2]<60)
        if good.any():
            ix=nd.distance_transform_edt(~good,return_distances=False,return_indices=True); col=cv2.GaussianBlur(c[ix[0],ix[1]],(0,0),3); col=np.where((XX<mid)[...,None],np.float32(np.median(c[good],0)),col).astype(np.float32) if notch else col; m=np.clip(cv2.GaussianBlur(cv2.dilate(add.astype(np.uint8),el(7)).astype(np.float32),(0,0),1.),0,1)*np.clip(cv2.GaussianBlur((cl>0).astype(np.float32),(0,0),1.)*2-.5,0,1); a=np.maximum(f[...,3],m*255); w=m[...,None]; c=c*(1-w)+col*w; f=np.dstack([c*(a[...,None]/255),a]).astype(np.float32)
    F=F.copy(); N=N.copy(); F[y0:y1]=f; N[y0:y1]=n; return F,N
def hipfit(F,N,B,reach=105,inset=2.,seat=5.):
    "the hips go on from the shirt: at the hem the trousers are as wide as the body, further down everything is where it was"
    ys=np.where((B[...,3]>127).any(1))[0]
    if not len(ys): return F,N
    hem=ys[-1]; b=np.where((B[hem-16:hem-5,:,3]>127).any(0))[0]; n=np.where((N[hem+3:hem+9,:,3]>127).any(0))[0]
    if len(b)<30 or len(n)<30: return F,N
    dl=b[0]+inset-n[0]; dr=b[-1]+seat-n[-1]; H,W=F.shape[:2]; y0,y1=max(0,hem-40),min(H,hem+reach); Y,X=np.mgrid[y0:y1,:W].astype(np.float32)
    t=np.clip((Y-hem-4)/(reach-4),0,1); w=1-t*t*(3-2*t); l,r=n[0]+dl*w,n[-1]+dr*w; u=np.clip((X-l)/np.maximum(r-l,1),0,1); u=u*u*(3-2*u); mx=X-(dl*(1-u)+dr*u)*w; o=[]
    for z in (F,N): q=z.copy(); q[y0:y1]=np.clip(cv2.remap(z,mx.astype(np.float32),Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT),0,255); o.append(q)
    return o
class Back(Limb):
    "the body above the hips, bends in the back and in the neck; hair and cloth on it come a little later"
    def __init__(s,q,J,loose): Limb.__init__(s,q,J,soft=(55,12)); s.A=q[...,3].astype(np.float32); s.loose=loose
    def draw(s,T,X,Y,moved=None):
        v=s.back(T,X,Y,0.); mx,my=v[...,0].astype(np.float32),v[...,1].astype(np.float32)
        if moved is not None:
            for m,d in zip(s.loose,moved):
                if m.any(): w=cv2.remap(m,mx-float(d[0])*.5,my-float(d[1])*.5,cv2.INTER_LINEAR); mx=mx-w*float(d[0]); my=my-w*float(d[1])
        a=cv2.remap(s.A,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT); c=cv2.remap(s.C,mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).clip(0,255); return np.dstack([c*(a/255)[...,None],a])
def lined(q,part=None,width=2.5):
    "a line of ink along the edge, even and unbroken as in the paintings; part (0..1): where"
    a=q[...,3]; ys,xs=np.nonzero(a>8)
    if not len(ys): return q
    y0,y1,x0,x1=max(ys.min()-3,0),ys.max()+4,max(xs.min()-3,0),xs.max()+4; r=q[y0:y1,x0:x1]; a=r[...,3]; h,w=a.shape
    b=cv2.GaussianBlur(cv2.resize(a,(w*2,h*2),interpolation=cv2.INTER_LINEAR),(0,0),2.2); d=cv2.distanceTransform((b>127).astype(np.uint8),cv2.DIST_L2,5)/2
    k=cv2.resize(np.clip(width+.5-d,0,1).astype(np.float32),(w,h),interpolation=cv2.INTER_AREA)[...,None]
    if part is not None: k=k*part[y0:y1,x0:x1,None]
    q=q.copy(); q[y0:y1,x0:x1,:3]=r[...,:3]*(1-k)+np.float32((14,8,10))*k*(a[...,None]/255); return q
def below(T,X,Y,lo,hi):
    "0 near the joint at the top, 1 further down the limb"
    v=T[1]-T[0]; t=((X-T[0][0])*v[0]+(Y-T[0][1])*v[1])/(v@v); return np.clip((t-lo)/(hi-lo),0,1).astype(np.float32)
class Slant:
    def __init__(s,cfg):
        if 'made' in cfg: s.from_side(cfg); return
        s.cfg=cfg; sh=src(cfg['base']).shape[:2]; sh=(max(sh[0],cfg.get('h',0)+2*PAD),max(sh[1],cfg.get('w',0)+2*PAD)); s.h,s.w=sh; s.c,s.s,s.k=cfg.get('cos',.72),cfg.get('sin',.69),cfg.get('tilt',.2); s.dir=cfg['dir']; s.to=cfg['toward']  # dir: he walks to the left -1 or right 1; toward: comes nearer 1, goes away -1
        s.L={}
        for n in ('farm','far','near','narm'):
            c=cfg[n]; q=piece(c,sh); q=trousers(q,cfg) if n in ('far','near') else q; s.L[n]=Limb(q,P0(c['joints']),fix=c.get('fix'),soft=c.get('bend',(24,12,10) if n in('far','near') else (15,8)),tone=c.get('tone',(1,1,1)))
        for n,f in cfg.get('fat',{}).items(): s.L[n].fat=f
        s.sole=cfg['sole']+PAD; s.xc=cfg['middle']+PAD; near=s.L['near'].J; far=s.L['far'].J; s.hipn=near[0]; s.hipf=P0(cfg['farhip']) if 'farhip' in cfg else far[0]; s.root=(s.hipn+s.hipf)/2
        t=piece(cfg['body'],sh); s.B=Back(t,s.back_joints(cfg),s.loose(cfg['base'],sh)); up=cfg.get('ankle',48); H=s.sole-s.root[1]; g=dict(cfg.get('gait',{})); sink=g.pop('sink',2.); leg=(H-up+sink)/2; s.g=gait_(leg,leg,up,cfg.get('ball',50),cfg.get('heel',14),cfg.get('stride',330),sink=sink,**g); s.foot={}
        for n in ('near','far'): # the foot in the plane he walks in, taken from the painting where it stands flat
            J=s.L[n].J; v=[J[3]-J[2],J[4]-J[3]]; s.foot[n]=[np.array([s.dir*a[0]/s.c,-(a[1]-s.dir*a[0]/s.c*s.s*s.k*s.to)]) for a in v]
        s.lat=(abs(s.hipn[0]-s.hipf[0])/2,cfg.get('feet',5.)*(1-.55*getattr(s.g,'her',0.))) # half the width between hips and feet, on the screen
    def from_side(s,cfg):
        import side
        S=side.Side(cfg['made'],side.CFG[cfg['made']]); s.cfg=dict(cfg,base=cfg['made']); s.h,s.w=S.h,S.w; s.c,s.s,s.k=1.,0.,0.; s.dir,s.to=-1,0; s.L=dict(near=S.near,far=S.far,narm=S.narm,farm=S.farm); s.L['farm'].fix=20
        if 'farm' in cfg: c=cfg['farm']; o_=s.L['farm']; s.L['farm']=Limb(piece(c,src(c['from']).shape[:2]),P0(c['joints']),fix=c.get('fix'),soft=c.get('bend',(15,8)),tone=c.get('tone',(1,1,1)))
        for n,f in cfg.get('fat',{}).items(): s.L[n].fat=f
        s.sole=S.cfg['sole']+PAD; s.hipn=S.near.J[0]; s.hipf=S.near.J[0]+[3,2]; s.root=S.root.astype(np.float64); s.cfg['farshoulder']=S.cfg['farshoulder']; o=S.g; s.g=gait_(o.t,o.s,o.up,o.ball,o.heel,cfg.get('stride',o.stride),**cfg.get('gait',{})); s.foot={}
        for n in ('near','far'): J=s.L[n].J; s.foot[n]=[np.array([-a[0],-a[1]]) for a in (J[3]-J[2],J[4]-J[3])]
        s.lat=(0.,0.); t=S.torso; q=np.dstack([t.C*(t.A/255)[...,None],t.A]).astype(np.float32); s.B=Back(q,s.back_joints(s.cfg),s.loose(cfg['made'],(s.h,s.w)))
    def back_joints(s,cfg):
        r=s.root; b=cfg.get('spine'); 
        if b: return np.vstack([[r],P0(b)])
        n=((P0(cfg['nearshoulder']) if 'nearshoulder' in cfg else s.L['narm'].J[0])+(P0(cfg['farshoulder']) if 'farshoulder' in cfg else s.L['farm'].J[0]))/2; k=np.array([n[0],n[1]-38]); return np.array([r,r*.45+n*.55,k,k-[0,60.]])
    def loose(s,i,sh):
        from flexmap import flex,S as FS,M as FM
        who,O=flex(art(i)); u=8//FS; o=[]
        for m in O: m=cv2.resize(m,None,fx=u,fy=u,interpolation=cv2.INTER_LINEAR); m=np.pad(m,((PAD-FM*8,0),(PAD-FM*8,0)))[:sh[0],:sh[1]]; o.append(np.pad(m,((0,sh[0]-m.shape[0]),(0,sh[1]-m.shape[1]))).astype(np.float32))
        return o
    def at(s,f,u,side,x): "forward, up, side (+1 near), its place across the screen -> screen"; return np.array([x+s.dir*f*s.c,s.sole-u+(f*s.s*s.to)*s.k+side*s.cfg.get('side',2.)])
    def leg(s,ph,n,moved=(0,0)):
        side=1 if n=='near' else -1; H,K,A,p=s.g.leg(ph); hx=(s.hipn if n=='near' else s.hipf)[0]+moved[0]; nx=s.cfg.get('nearside',1); fx=s.root[0]+side*nx*s.lat[1]; hy=(s.hipn if n=='near' else s.hipf)[1]-s.root[1]+moved[1]
        r=lambda u:(H[1]-u)/H[1]; X=lambda u:hx+(fx-hx)*r(u); sg=lambda q:s.at(q[0],q[1],side*r(q[1]),X(q[1]))+[0,hy*(1-r(q[1]))]; M=lambda v,a:np.array([v[0]*np.cos(a)-v[1]*np.sin(a),v[0]*np.sin(a)+v[1]*np.cos(a)])
        t=p if p>0 else min(0.,p+np.radians(40)) if ph%1<=s.g.off else p*min(1.,(ph%1-s.g.off)/.14+.25); B=A+M(s.foot[n][0],p); E=B+M(s.foot[n][1],t); out=[sg(H),sg(K),sg(A)]; x=X(A[1]); q=lambda v:s.at(v[0],v[1],side*r(A[1]),x)+[0,hy*(1-r(A[1]))]; o=np.array(out+[q(B),q(E)]); o[2:]-=[0,4. if n=='far' and s.s<.1 and getattr(s.g,'small',1.)<.9 else 0.]; return (s.true(o,s.L[n].J,s.dir) if s.s>.1 or s.cfg.get('run') else o),A
    def arm(s,ph,n,at):
        c=s.cfg.get(n,{}); J=s.L[n].J; a,e=s.g.swing(ph); a+=np.radians(c.get('ahead',0)); l=[np.hypot(*(J[i+1]-J[i])) for i in range(3)]; out=c.get('out',(0,0,0)); T=[np.array(at,np.float64)]; v=np.sin(2*np.pi*(ph-.02)); w=[a,a+e,a+e+.06+np.radians(whole_(s.g,ph)['wrist'])*1.5]
        for i in range(3):
            v=np.sqrt(max(l[i]**2-out[i]**2,1.)); T.append(T[-1]+[out[i]+s.dir*v*np.sin(w[i])*s.c,v*np.cos(w[i])+v*np.sin(w[i])*s.s*s.k*s.to])
        T=np.array(T)
        if s.cfg.get('run'): # an arm stays as long as it is
            for i in range(2):
                v=T[i+1]-T[i]; m=np.hypot(*v); b=np.hypot(*(J[i+1]-J[i])); T[i+1:]+=v/m*(np.clip(m,b*(.90,.86)[i],b*1.02)-m)
        return T
    def true(s,T,J,d):
        "thigh, shin and foot keep their lengths however he puts them: the knee goes where they meet"
        l=lambda P,i:np.hypot(*(P[i+1]-P[i])); a,b=(np.clip(l(T,i),l(J,i)*.93,l(J,i)*1.03) for i in(0,1)); v=T[2]-T[0]; m=np.hypot(*v); r=min(m,(a+b)*.999); v=v/m
        e=T[0]+v*r-T[2]; T[2:]+=e; c=np.clip((a*a+r*r-b*b)/(2*a*r),-1,1); u=np.array([v[1],-v[0]]); u=u if u[0]*d>0 else -u; T[1]=T[0]+a*(c*v+np.sqrt(1-c*c)*u)
        for i in(2,3): v=T[i+1]-T[i]; m=np.hypot(*v); T[i+1:]+=v/max(m,1e-6)*(np.clip(m,l(J,i)*.9,l(J,i)*1.06)-m)
        return T
    def tidy(s,q):
        "a bent arm leaves no thorns"
        if not s.cfg.get('run'): return q
        a=np.clip(q[...,3],0,255).astype(np.uint8); o=cv2.morphologyEx(a,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13))).astype(np.float32); o=np.minimum(cv2.GaussianBlur(o,(0,0),.8),q[...,3]); return q*(o/np.maximum(q[...,3],1e-3))[...,None]
    def full(s,n,T,body=0.):
        "a limb that bends would become thinner there: each of its two bones is drawn as thick as it is painted"
        if not s.cfg.get('run'): return
        L=s.L[n]; J=L.J
        if not hasattr(s,'thick'): s.thick={}; s.fat0={}
        def wid(q,a,b,t):
            c=a+(b-a)*t; v=(b-a)/max(np.hypot(*(b-a)),1e-3); m=np.array([-v[1],v[0]]); u=np.arange(-60,60,.5); P=c+u[:,None]*m; A=cv2.remap(q[...,3].astype(np.float32),np.float32(P[:,0])[None],np.float32(P[:,1])[None],1)[0]>127; k=len(u)//2
            if not A[k]: return 0.
            i=k
            while i>0 and A[i-1]: i-=1
            j=k
            while j<len(A)-1 and A[j+1]: j+=1
            return (j-i)*.5
        def look(T):
            T=np.asarray(T,np.float64); lo=T.min(0)-90; hi=T.max(0)+90; Y,X=np.mgrid[0:int(hi[1]-lo[1]),0:int(hi[0]-lo[0])].astype(np.float32); q=L.draw(T,X+np.float32(lo[0]),Y+np.float32(lo[1]),body=body); return [[wid(q,T[b]-lo,T[b+1]-lo,t) for t in(.4,.55,.7)] for b in(0,1)]
        if n not in s.thick:
            s.fat0[n]=list(L.fat) if L.fat else [1.]*(len(J)-1); L.fat=list(s.fat0[n]); b=body; body=0.; s.thick[n]=look(J); body=b
        L.fat=list(s.fat0[n])
        for _ in range(2):
            w=look(T)
            for b in(0,1):
                r=[p/x for p,x in zip(s.thick[n][b],w[b]) if x>8 and p>8]
                if r: L.fat[b]=float(np.clip(L.fat[b]*(1+(np.median(r)-1)*.9),s.fat0[n][b]*.9,s.fat0[n][b]*1.3))
    def draw(s,near,shape=None,shift=(0,0)):
        if s.cfg.get('run'):
            for n in ('near','far'): s.L[n].soft=s.cfg['legsoft']
            for n in ('narm','farm'): s.L[n].soft=s.cfg['armround']
        h,w=shape or (s.h,s.w); Y,X=np.mgrid[:h,:w].astype(np.float32); X=X+shift[0]; Y=Y+shift[1]; far=(near+.5)%1; g=g_=s.g; c=s.cfg; e=c.get('ease',1.); lean=c.get('lean',2.); J=lambda n:s.L[n].J[0]
        two=lambda x:np.cos(4*np.pi*(near-x)); one=lambda x:np.cos(2*np.pi*(near-x)); R=lambda d:np.radians(d)*s.dir
        sway=np.array([s.s*(1 if s.to>=0 else 1)*c.get('sway',5.)*e*np.sin(2*np.pi*(near-.03))*c.get('nearside',1),0.])         # the weight goes over the foot that stands
        root=np.array([s.root[0],s.sole-g.hip(near)])+sway*.8
        # the back bends and straightens, the shoulders turn against the hips, the head follows a little later
        W=whole_(g,near); V=whole_(g,far); tall=g.t+g.s; bl=(W['bend'][0]+V['bend'][0])/2,(W['bend'][1]+V['bend'][1])/2,(W['bend'][2]+V['bend'][2])/2
        A=[R(lean*.6+e*bl[0]),R(lean+e*bl[1]),R(lean*.35+e*bl[2])]; T=[root]
        for k in range(3): T.append(T[-1]+rot(A[k])@(s.B.J[k+1]-s.B.J[k]))
        T=np.array(T); chest=lambda p:T[1]+rot(A[1])@(np.asarray(p)-s.B.J[1])
        # shoulders and hips turn and tilt as those of the captured one do: half their width is .225 and .093 of a leg
        tw=.225*tall*e*c.get('turn',(.55 if c.get('run') else 1.) if s.s<.1 else (.6 if c.get('run') else .7)); si=lambda d:np.sin(np.radians(d)); an,af=si(W['chest']),si(V['chest']); rise=np.array([0,1.2*e*two(.05)]); tn,tf=(np.array([0,-.225*tall*e*si(q['tip'])*(.8 if s.s<.1 else 0. if c.get('run') else .35)]) for q in (W,V))
        na=chest(P0(c['nearshoulder']) if 'nearshoulder' in c else J('narm'))+[s.dir*tw*an*s.c,s.to*tw*an*.12]+rise+tn; fa=chest(P0(c['farshoulder']) if 'farshoulder' in c else J('farm'))+[s.dir*tw*af*s.c,s.to*tw*af*.12]+rise+tf
        hw=.093*tall*e; f_=s.s<.1; hn=np.array([s.dir*hw*si(W['pelvis'])*s.c,-hw*si(W['drop'])])+sway; hf=np.array([s.dir*hw*si(V['pelvis'])*s.c+s.dir*(c.get('tuck',15.) if f_ else 0.)*np.clip(one(.0),0,1)**.7-s.dir*(c.get('behind',11.)*(1. if e>.9 else 0.) if f_ else 0.)*np.clip(-one(.0),0,1)**.6,-hw*si(V['drop'])])+sway
        if c.get('run'): # the painted hips of the run were fitted by eye
            hr=c.get('hips',6.)*e*(1. if f_ else 0.); hn=np.array([s.dir*hr*one(.02)*s.c,1.8*e*max(0.,-np.sin(2*np.pi*(near-.04)))*f_])+sway; hf=np.array([-s.dir*hr*one(.02)*s.c*.3+s.dir*(c.get('tuck',15.) if f_ else 0.)*np.clip(one(.0),0,1)**.7-s.dir*(c.get('behind',11.) if f_ else 0.)*np.clip(-one(.0),0,1)**.6,1.8*e*max(0.,np.sin(2*np.pi*(near-.04)))*f_])+sway
        ln,An=s.leg(near,'near',hn); lf,Af=s.leg(far,'far',hf)
        def shade(n,A): b=np.clip((A[0]+70)/140,0,1); b=b*b*(3-2*b); lo,hi=c.get('shade',{}).get(n,(.86,1.)); return lo+(hi-lo)*b
        o=np.zeros((h,w,4),np.float32); D=[]; ink=c.get('ink',2.5)
        h_=getattr(g,'her',0.); hair=np.array([-s.dir*s.c*(c.get('drag',2.)+(4.2+2.6*h_)*e*np.sin(4*np.pi*(near-.20-.03*h_))),(2.8+1.*h_)*e*two(.40+.03*h_)]); fold=np.array([-s.dir*(.6+1.3*e*np.sin(4*np.pi*(near-.24))),.8*e*two(.42)])
        af_,an_=s.arm(far,'farm',fa),s.arm(near,'narm',na); hip=s.s<.1
        s.full('farm',af_,A[1]); s.full('narm',an_,A[1]); s.full('far',lf); s.full('near',ln)
        D.append(lambda:lined(s.tidy(s.L['farm'].draw(af_,X,Y,body=A[1])),below(af_,X,Y,.3,.6),ink))
        TB=s.B.draw(T,X,Y,moved=(hair,fold)); F_,N_=s.L['far'].draw(lf,X,Y,shade=(1.,shade('far',Af))),s.L['near'].draw(ln,X,Y,shade=(1.,shade('near',An))); F_,N_=hipfit(F_,N_,TB) if hip and c.get('hipfit') else (F_,N_); TF,TN=waist(F_,N_,TB,s.dir if hip and (lf[1][0]-ln[1][0])*s.dir>(45 if c.get('run') else 4) else 0,(ln[0][0]+lf[0][0])/2-X[0,0],notch=bool(c.get('run')) and not hip and s.to<0 and (lf[1][0]-ln[1][0])*s.dir>10); hem_=np.where((TB[...,3]>127).any(1))[0][-1]
        D.append(lambda:lined(TF,below(lf,X,Y,.3,.5),ink))
        D.append(lambda:lined(TN,below(ln,X,Y,*c.get('legline',(.35,.6))),ink))
        D.append(lambda:TB); D.append(lambda:lined(s.tidy(s.L['narm'].draw(an_,X,Y,body=A[1])),below(an_,X,Y,.35,.65),ink))
        Z=[d() for d in D]; el=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
        for i,n in ((1,5),(0,11)): # what peeps out from behind by a hair is not shown
            front=np.max([z[...,3] for z in Z[i+1:]],0); bare=((Z[i][...,3]>90)&(front<128)).astype(np.uint8); full=cv2.morphologyEx(bare,cv2.MORPH_OPEN,el(n)); thin=(bare>0)&(cv2.dilate(full,el(5))==0)
            near_=cv2.dilate((front>127).astype(np.uint8),el(2*n+1))>0; thin&=near_
            if i==1 and not hip: thin[:]=False
            if i==1: big_=cv2.morphologyEx(bare,cv2.MORPH_OPEN,el(15)); nl,lb=cv2.connectedComponents(bare,connectivity=8); keep_=np.zeros(nl,bool); keep_[np.unique(lb[big_>0])]=True; keep_|=np.bincount(lb.ravel(),minlength=nl)>900; keep_[np.unique(lb[int(max(0,s.sole-Y[0,0]-85)):])]=True; keep_[0]=True; thin|=~keep_[lb]; full=full&keep_[lb].astype(np.uint8)
            if i==0: nl,lb=cv2.connectedComponents(bare,connectivity=8); keep_=np.zeros(nl,bool); keep_[np.unique(lb[full>0])]=True; keep_[0]=True; thin=~keep_[lb]
            if i==1 and c.get('run') and not hip and s.to<0: thin&=~(Y-Y[0,0]<hem_+120)
            if i==1 and hip and (lf[1][0]-ln[1][0])*s.dir>(45 if c.get('run') else 4): thin&=~(((X-(ln[0][0]+lf[0][0])/2)*s.dir>0)&(Y-Y[0,0]<hem_+100)) # there the thigh was joined to the belly
            if thin.any(): g=1-cv2.GaussianBlur(cv2.dilate(thin.astype(np.uint8),el(7)).astype(np.float32),(0,0),.7); g=np.where(cv2.dilate(full,el(3))>0,1,g); Z[i]=Z[i]*g[...,None]
        if s.cfg.get('noarm'): Z=Z[:-1]
        for z in Z: o=over(o,z)
        if s.s<.1 and getattr(g_,'small',1.)<.9: # crumbs of the leg behind
            al=(o[...,3]>90).astype(np.uint8); keep=cv2.dilate(cv2.morphologyEx(al,cv2.MORPH_OPEN,el(9)),el(5)); keep=np.maximum(cv2.GaussianBlur(keep.astype(np.float32),(0,0),.7),(Y<root[1]-20).astype(np.float32)); o=o*keep[...,None]
        o=lined(o,None,ink)
        return o
def show(S,L,z=.62,cols=6,v=90,box=None,f='/tmp/w.jpg'):
    T=[]
    for k in L:
        im=bg(S.draw((k/12)%1),v); 
        if box: im=im[PAD+box[1]:PAD+box[3],PAD+box[0]:PAD+box[2]]
        im=cv2.resize(im,None,fx=z,fy=z,interpolation=cv2.INTER_AREA if z<1 else cv2.INTER_CUBIC); cv2.putText(im,'%g'%k,(6,18),0,.55,(255,255,255),1); T.append(im)
    T+=[np.zeros_like(T[0])]*(-len(T)%cols); cv2.imwrite(f,np.vstack([np.hstack(T[i:i+cols]) for i in range(0,len(T),cols)])[...,::-1],[1,92])
if __name__=='__main__':
    from slant_cfg import CFG
    a=sys.argv; S=Slant(CFG[a[1]]); L=[float(x) for x in a[2].split(',')] if len(a)>2 and a[2]!='-' else range(12); show(S,L,z=float(a[3]) if len(a)>3 else .62,box=tuple(map(int,a[4].split(','))) if len(a)>4 else None,cols=int(a[5]) if len(a)>5 else 6)
