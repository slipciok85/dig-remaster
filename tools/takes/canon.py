"""every take in one and the same space: the paintings of the game, a little finer. canon.Clip(film, person, sight): D n x h x w x 4 the different drawings, at t[i] frames;
pixel (0, 0) of them lies at (x0, y0) from the ground point"""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2,os,hashlib,pickle
import takes
FX,FY=1.10,1.15           # pixels here for one of the paintings
WIDE=1.052
_ref={}
def ref(p,s):
    "the standing painting of the game: rgba float straight, ground point"
    if (p,s) not in _ref:
        from make import Suits
        global _S
        try: _S
        except NameError: _S=Suits(new=True)
        c=takes.arts()[p,s]; a=_S.art(c['art'],0).astype(np.float32); al=a[...,3:]/255; a=np.dstack([np.where(al>0,a[...,:3]/np.maximum(al,1e-3),0).clip(0,255) if a[...,:3].max()<=255 else a[...,:3],a[...,3]]); _ref[p,s]=(a,c['middle'],c['sole'])
    return _ref[p,s]
def pre(q): q=q.astype(np.float32); return np.dstack([q[...,:3]*q[...,3:]/255,q[...,3]])
def straight(q): a=q[...,3:]; return np.dstack([np.where(a>1,q[...,:3]*255/np.maximum(a,1),0).clip(0,255),q[...,3].clip(0,255)])
def warp(q,M,size):
    "q premultiplied float; M from the pixels here to the pixels there"
    k=np.sqrt(abs(M[0,0]*M[1,1])); q=cv2.GaussianBlur(q,(0,0),.5*np.sqrt(1/k**2-1)) if k<.8 else q
    return cv2.warpAffine(q,M.astype(np.float32),size,flags=cv2.INTER_LANCZOS4,borderMode=cv2.BORDER_CONSTANT)
def distinct(P):
    "the frames that are drawings of their own: many films hold each one for two frames"
    s=np.stack([cv2.resize(pre(p),None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA) for p in P]); d=np.abs(np.diff(s,axis=0)).mean((1,2,3)); n=len(d)//2; e=d[:2*n].reshape(-1,2); m=e.sum(1)>max(.25,.3*np.percentile(e.sum(1),90)); r=np.median((e[:,0]/np.maximum(e.sum(1),1e-6))[m]) if m.any() else .5
    if r<.12: return list(range(0,len(P),2))
    if r>.88: return [0]+list(range(1,len(P),2))
    near=[max(d[max(0,i-2)],d[min(len(d)-1,i)]) for i in range(1,len(P))]; return [0]+[i for i in range(1,len(P)) if d[i-1]>.15*near[i-1]]
def register(f,p,s,sx,sy,root,upper=False):
    "finer than from the edges alone: M from the film to the space here"
    a,mx,so=ref(p,s); W,H=700,700; R=np.float32((350,640)); A=np.float32([[FX,0,R[0]-mx*FX],[0,FY,R[1]-so*FY]]); T=warp(pre(a),A,(W,H)); g=lambda q:cv2.GaussianBlur((q[...,:3]@np.float32((.3,.5,.2))+(255-q[...,3])*.55)/255,(0,0),1.2).astype(np.float32)
    M0=np.float32([[sx*FX,0,R[0]-root[0]*sx*FX],[0,sy*FY,R[1]-root[1]*sy*FY]]); F=pre(f); one=warp(F,M0,(W,H)); m=(T[...,3]>10).astype(np.uint8); 
    if upper: m[int(R[1]-FY*330):]=0
    m=cv2.dilate(m,np.ones((15,15),np.uint8))*255; Q=np.eye(2,3,dtype=np.float32)
    try: cc,Q=cv2.findTransformECC(g(T),g(one),Q,cv2.MOTION_AFFINE if not upper else cv2.MOTION_TRANSLATION,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,200,1e-6),m,3)
    except cv2.error: cc=0
    # Q goes from there to here: turned round, without shear
    B=cv2.invertAffineTransform(Q); B[0,1]=B[1,0]=0; M=np.float32([[B[0,0]*M0[0,0],0,B[0,0]*M0[0,2]+B[0,2]],[0,B[1,1]*M0[1,1],B[1,1]*M0[1,2]+B[1,2]]]); two=warp(F,M,(W,H)); return M,T,two,cc,Q
def colours(T,two):
    "from the colours of the film to those of the painting"
    ok=(T[...,3]>250)&(two[...,3]>250); e=cv2.erode(ok.astype(np.uint8),np.ones((5,5),np.uint8))>0; gx=np.abs(cv2.Sobel(T[...,:3].mean(2),cv2.CV_32F,1,0))+np.abs(cv2.Sobel(T[...,:3].mean(2),cv2.CV_32F,0,1)); e&=gx<40; x=two[e][:,:3]; y=T[e][:,:3]
    for _ in range(3):
        X=np.c_[x,np.ones(len(x))]; K=np.linalg.lstsq(X,y,rcond=None)[0]; r=np.abs(X@K-y).max(1); g=r<max(14,np.percentile(r,75)); x,y=x[g],y[g]
    return K.T.astype(np.float32),float(np.abs(x-y).mean()),float(np.abs(np.c_[x,np.ones(len(x))]@K-y).mean())
HEADX,HEADY=1.10,.925   # the heads of the films are a little narrower and taller than ours
def headmap(hx,hy,w,h,x0,y0,turn=0.):
    "where in the figure as it was drawn each pixel of the one with our head comes from. hx, hy: head, in pixels here from the ground point; turn: how far it is turned against the one that stands, clockwise as it is seen"
    if abs(turn)>.02:
        X,Y=np.meshgrid(np.arange(w,dtype=np.float32)+x0,np.arange(h,dtype=np.float32)+y0); c,s=np.cos(turn),np.sin(turn); a,b=X-hx,Y-hy; dx=a*c+b*s; dy=-a*s+b*c; t=dy-15; near=1-np.clip((np.abs(dx)-64)/70,0,1); near=near*near*(3-2*near); up=1-np.clip((t-16)/32,0,1); up=up*up*(3-2*up); top=1-np.clip((-t-150)/60,0,1)
        ox=-dx*(1-1/HEADX)*near*up*top; oy=np.where(t<0,t*(1/HEADY-1)*near*top,0); return X+ox*c-oy*s-x0,Y+ox*s+oy*c-y0
    X,Y=np.meshgrid(np.arange(w,dtype=np.float32)+x0,np.arange(h,dtype=np.float32)+y0); dx=X-hx; t=Y-(hy+15); near=1-np.clip((np.abs(dx)-64)/70,0,1); near=near*near*(3-2*near); up=1-np.clip((t-16)/32,0,1); up=up*up*(3-2*up)
    return X-dx*(1-1/HEADX)*near*up-x0,np.where(t<0,Y+t*(1/HEADY-1)*near,Y)-y0
def table(T,two,K,also=None):
    "colours again, each material for itself: 33 x 33 x 33 x 3"
    c=[];d=[]
    for T,two in [(T,two)]+([also] if also else []): a,b=pairs(T,two,K); c+=a; d+=b
    c,d=np.array(c),np.array(d); g=np.stack(np.meshgrid(*[np.arange(33)*8.]*3,indexing='ij'),-1).reshape(-1,3).astype(np.float32); r=((g[:,None]-c[None])**2).sum(2); w=np.exp(-r/(2*17**2)); out=g@K[:,:3].T+K[:,3]+(w[...,None]*d[None]).sum(1)/(w.sum(1)[:,None]+.12); return out.reshape(33,33,33,3).astype(np.float32),(c,d)
def pairs(T,two,K):
    ok=(T[...,3]>250)&(two[...,3]>250); e=cv2.erode(ok.astype(np.uint8),np.ones((5,5),np.uint8))>0; flat=lambda q:cv2.dilate(q[...,:3].max(2),np.ones((3,3)))-cv2.erode(q[...,:3].min(2),np.ones((3,3)))
    var=lambda q:np.sqrt(sum(np.maximum(cv2.blur(q[...,k]**2,(3,3))-cv2.blur(q[...,k],(3,3))**2,0) for k in range(3))); e&=(var(T)<16)&(var(two)<14); yy=np.nonzero(T[...,3].max(1)>127)[0][0]; h=np.zeros_like(e); h[:yy+62]=True; c=[];d=[]
    for part,n,least in ((e,40,45),(e&h,12,18)):
      x=two[part][:,:3].astype(np.float32); y=T[part][:,:3].astype(np.float32); cv2.setRNGSeed(7); _,l,C=cv2.kmeans(x,n,None,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,60,.2),2,cv2.KMEANS_PP_CENTERS); l=l[:,0]
      for i in range(n):
        q=y[l==i]
        if len(q)<least: continue
        m=np.median(q,0); m=np.median(q[np.abs(q-m).max(1)<40],0) if (np.abs(q-m).max(1)<40).sum()>40 else m
        if np.percentile(np.abs(q-m).max(1),50)>34: continue
        f=C[i]@K[:,:3].T+K[:,3]; c.append(C[i]); d.append(np.clip(m-f,-60,60))
    return c,d
def look(G,c):
    "c h x w x 3 through the table"
    s=c.shape; v=np.clip(c.reshape(-1,3)/8,0,31.999); i=v.astype(int); f=(v-i).astype(np.float32); o=0
    for a in range(8):
        k=[(a>>b)&1 for b in range(3)]; w=np.prod([f[:,b] if k[b] else 1-f[:,b] for b in range(3)],0); o=o+G[i[:,0]+k[0],i[:,1]+k[1],i[:,2]+k[2]]*w[:,None]
    return o.reshape(s)
_like={}
def headturn(J):
    "how far his head is turned in the picture, for each frame, against the first one: nose, eyes, ears and mouth moved together"
    from scipy.ndimage import gaussian_filter1d as gf,median_filter
    f=J[:,:11,:2]*np.float32((FX,FY)); a=f[0]-f[0].mean(0); R=[]
    for q in f: b=q-q.mean(0); R.append(np.arctan2((a[:,0]*b[:,1]-a[:,1]*b[:,0]).sum(),(a*b).sum()))
    R=np.unwrap(np.array(R)); return gf(median_filter(R,7,mode='nearest'),1.5,mode='nearest')
IVORY=('act_low_back39','act_low_back19.0','act_low_back19.1','act_low_slant28','act_low_back34') # the bone in his hands
GEM=('act_low_slant30',); PINK=('act_brink_slant44','act_brink_slant55','act_brink_slant56'); LAMP=('act_low_slant31','act_brink_slant9','act_low_slant52'); BALL=('act_low_slant32.0',); STEEL=('act_low_back34.1','act_low_slant35'); EARTH=('act_low_slant35','act_brink_slant38'); BLADE=('act_brink_slant38',)
def thing(film,q,raw,o,wrists,head):
    "what he holds in his hands has colours that no table of a person knows: they stay as they were drawn. The crystal is turquoise in the film, because green is what lies behind him there; here it is green"
    r,g,b=raw[...,0],raw[...,1],raw[...,2]; hi,lo=raw.max(-1),raw.min(-1); y,x=np.mgrid[:raw.shape[0],:raw.shape[1]].astype(np.float32); near=lambda d:np.min([np.hypot(x-w[0],y-w[1]) for w in wrists[:4]],0)<d; away=np.hypot(x-head[0],y-head[1])>74
    if film.startswith(IVORY): m=o&(g>r*.76)&(b>r*.48)&(r>118)&(hi-lo<120); q[m,:3]=raw[m]*np.float32((.97,.96,.94))
    if film.startswith(GEM): m=o&(np.minimum(g,b)-r>12)&(np.minimum(g,b)>70)&(np.abs(g-b)<70); v=np.stack([r*.62,np.maximum(g,b)*.98,r*.55+np.minimum(g,b)*.18],-1); q[m,:3]=v[m].clip(0,255)
    if film.startswith(PINK): # crystals that were drawn in magenta: green is what lies behind him there
        f=q.astype(np.float32); R,G_,B=raw[...,0].astype(np.float32),raw[...,1].astype(np.float32),raw[...,2].astype(np.float32); pink=np.minimum(R,B)-G_; u=(R+B)/2; v=np.stack([np.interp(u,(60,120,175,222,250),c) for c in ((10,22,52,104,176),(46,104,190,240,255),(30,54,96,140,196))],-1); w=np.clip((pink-8)/26,0,1)[...,None]*o[...,None]; q[...,:3]=(f[...,:3]*(1-w)+v*w).clip(0,255)
    if film.startswith(LAMP): m=o&near(118)&away&(((hi-lo<30)&(hi>34))|((r>195)&(g>r*.84)&(b>r*.36)&(b<r*.97))); q[m,:3]=raw[m]*.95
    if film.startswith(BALL): m=o&(b>r+36)&(b>118); q[m,:3]=raw[m]*.96
    if film.startswith(EARTH): m=o&away&(r>22)&(r<112)&(g<r*.48+4)&(b<r*.48+4); q[m,:3]=raw[m]
    if film.startswith(BLADE): # his jacket is as grey as the blade: only what lies by itself, away from his trunk
        n,l,st,ce=cv2.connectedComponentsWithStats((o&(hi-lo<30)&(hi>70)).astype(np.uint8),connectivity=4); hip=np.mean([wrists[4],wrists[5]],0)
        for k in range(1,n):
            if 60<st[k,4]<7000 and (ce[k,1]>hip[1]+52 or abs(ce[k,0]-hip[0])>92): m=l==k; q[m,:3]=raw[m]*.92
    if film.startswith(STEEL): m=o&away&(hi-lo<26)&(hi>60); q[m,:3]=raw[m]*.92
BENT={'act_brink_slant38.0':'act_brink_slant38.1','act_brink_slant38.2':'act_brink_slant38.1','act_low_shovel18.0':'act_low_shovel18.1','act_low_shovel18.2':'act_low_shovel18.1'}
def boots(a): m=a[...,3]>127; ys=np.nonzero(m.any(1))[0]; c=np.nonzero(m[ys[-1]-46:ys[-1]-4].any(0))[0]; return (c[0]+c[-1])/2
class Clip:
    def __init__(self,film,p,s,frames=None,like=None):
        z=takes.get(film,p,s); P=z['P']; self.film,self.p,self.s=film,p,s; sy=float(z['sy']); sx=float(z['sx']); root=z['root']; odd=abs(sx/sy-WIDE)>.04
        if odd: # stands otherwise than the painting of the game: only head and trunk count
            sx=sy*WIDE; a,mx,so=ref(p,s); import pose; big=np.zeros((a.shape[0]+60,a.shape[1]+160,4),np.float32); big[30:30+a.shape[0],80:80+a.shape[1]]=a; q=pose.track([big])[0]; me=z['T'][0]; J=[0,7,8,11,12]; root=(me[J,0].mean()-(q[J,0].mean()-80-mx)/WIDE*WIDE/sx,root[1])
        if 'M' in z.files: M,cc,K,b,c=np.float32(z['M']),1,None,0,0; T=two=warp(pre(P[0]),M,(700,700)); odd=False # known from the film that it goes on from
        elif film in BENT: # he bends down in the first picture: size and place are those of the one beside him who stands upright, whose boots are beside his
            q=takes.get(BENT[film],p,s); M,T,two,cc,Q=register(q['P'][0],p,s,float(q['sx']),float(q['sy']),q['root'],odd); f=lambda z:boots(z['P'][0])+z['at'][0]; M=M.copy(); d=np.float32((z['at'][0]-q['at'][0]-(f(z)-f(q)),z['at'][1]-q['at'][1])); M[:,2]+=M[:,:2]@d; T=cv2.warpAffine(P[0].astype(np.float32),M,(two.shape[1],two.shape[0])); K,b,c=None,0,0
        else: M,T,two,cc,Q=register(P[0],p,s,sx,sy,root,odd); K,b,c=colours(T,two)
        self.note='fits %.4f, moved %s, scale %.4f %.4f, colours %.1f -> %.1f'%(cc,np.round(M[:,2]-np.float32((350-root[0]*sx*FX,640-root[1]*sy*FY)),1),M[0,0]/(sx*FX),M[1,1]/(sy*FY),b,c)
        self.M=M
        self.two,self.T0,self.K=two,T,K; self.I=distinct(P) if frames is None else frames; n=len(self.I); h,w=P.shape[1:3]; x0=int(np.floor((M[0,2]-350)/8))*8-8; y0=int(np.floor((M[1,2]-640)/8))*8-8; x1=int(np.ceil((M[0,0]*w+M[0,2]-350)/8))*8+8; y1=int(np.ceil((M[1,1]*h+M[1,2]-640)/8))*8+8; self.x0,self.y0=x0,y0; N=M.copy(); N[:,2]-=np.float32((350+x0,640+y0)); D=[]
        from scipy.ndimage import gaussian_filter1d as gf
        J=z['T'].copy(); J[...,0]=(J[...,0]*M[0,0]+M[0,2]-350)/FX; J[...,1]=(J[...,1]*M[1,1]+M[1,2]-640)/FY
        hx=gf((J[:,0,0]*.5+(J[:,7,0]+J[:,8,0])*.25)*FX,1.5,mode='nearest'); hy=gf(J[:,0,1]*FY,1.5,mode='nearest'); I_=cv2.invertAffineTransform(N); self.head=np.c_[hx/FX,hy/FY]
        mx,my=headmap(hx[0],hy[0],700,700,-350,-640); also=None
        if like: other=_like.setdefault(like,None) or Clip(like,p,{'act_mag_slant1.0':'slant','act_brink_slant1.0':'slant','act_low_side9.1':'side','act_low_back20.0':'back'}.get(like,s),frames=[0]); _like[like]=other
        if film.startswith('turn'): # in the end he is seen from the other side
            o='behind' if s=='front' else 'front'; M2,T2,two2,cc2,Q2=register(P[-1],p,o,sx,sy,root); ex,ey=headmap(hx[-1],hy[-1],700,700,-350,-640); also=(T2,cv2.remap(two2,ex.astype(np.float32),ey.astype(np.float32),cv2.INTER_LINEAR)); self.note+='   the other end fits %.3f'%cc2
        self.G,self.note2=table(T,cv2.remap(two,mx.astype(np.float32),my.astype(np.float32),cv2.INTER_LINEAR),K,also) if not like else (other.G,other.note2)
        tilt=np.zeros(len(P)) if not film.startswith('act_') else headturn(J); tilt=tilt+float(z['tilt']) if 'tilt' in z.files else tilt; self.tilt=tilt
        for i in self.I:
            mx,my=headmap(hx[i],hy[i],x1-x0,y1-y0,x0,y0,tilt[i]); q=straight(cv2.remap(pre(P[i]),(mx*I_[0,0]+I_[0,2]).astype(np.float32),(my*I_[1,1]+I_[1,2]).astype(np.float32),cv2.INTER_LANCZOS4,borderMode=cv2.BORDER_CONSTANT)); o=q[...,3]>0; raw=q[...,:3].copy(); q[o,:3]=look(self.G,q[o,:3][None])[0].clip(0,255)
            thing(film,q,raw,o,[((J[i,k,0]*FX)-x0,(J[i,k,1]*FY)-y0) for k in (15,16,19,20,23,24)],((hx[i]-x0),(hy[i]-y0)))
            q[...,3]=np.where(q[...,3]<6,0,q[...,3]); D.append(np.round(q).astype(np.uint8))
        self.D=np.stack(D); self.t=np.array(self.I,float); self.end=len(P); self.J=J # joints of every frame, in pixels of the paintings from the ground point
if __name__=='__main__':
    import glob
    for f in sorted(glob.glob('/home/claude/work/drawn/fig/*.npz')):
        n=os.path.basename(f)[:-4]; film=next(k for k in sorted(takes.CLIPS,key=len,reverse=True) if n.startswith(k+'_')); p,s=n[len(film)+1:].split('_'); c=Clip(film,p,s); print('%-14s %-7s %-7s %3d of %3d'%(film,p,s,len(c.I),c.end),c.D.shape[1:3],c.note,flush=True)
