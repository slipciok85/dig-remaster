"the two green screens: straight lines where they were in 1995, the painted dust behind them, the writing from its own pixels"
from logo import *
def peaks(v,step):
    b=v-cv2.blur(v.reshape(1,-1),(25,1)).ravel(); q=[]
    for x in range(1,len(v)-1):
        if b[x]>=b[max(0,x-6):x+7].max() and b[x]>.35*np.sort(b)[-6:].mean():
            s=b[max(0,x-1):x+2].clip(0); q.append((float((s*np.arange(max(0,x-1),max(0,x-1)+len(s))).sum()/s.sum()),float(b[x])))
    return q
def lines(Bg,x0=0):
    g=Bg[:,x0:].astype(np.float32)[...,1]; return [(x+x0,a) for x,a in peaks(np.median(g,0),40)],peaks(np.median(g[:, :],1),30)
def clone(a,x,y,r,dx,dy):
    "paints a spot over with what lies beside it"
    x,y,r=int(x),int(y),int(r); Y,X=np.mgrid[-r:r+1,-r:r+1]; m=st(1-np.hypot(X,Y)/r,0,.35)[...,None].astype(np.float32); s=a[y+dy-r:y+dy+r+1,x+dx-r:x+dx+r+1]; t=a[y-r:y+r+1,x-r:x+r+1]; a[y-r:y+r+1,x-r:x+r+1]=t*(1-m)+(s)*m
def screen(k,Bg,x0=0,half=24,keep=None,holes=(),fill=None):
    "the painting without its lines, and with straight ones"
    P=painted(k).astype(np.float32); o=smooth(Bg.astype(np.uint8)).astype(np.float32); V,Hz=lines(Bg,x0); print('lines',[round(x,1) for x,_ in V],[round(y,1) for y,_ in Hz])
    for x,y,r,dx,dy in holes: clone(P,x,y,r,dx,dy); clone(o,x*w/W,y*h/H,r*w/W+2,int(dx*w/W),int(dy*h/H))
    P1=P.copy()
    if fill is not None: # writing must not be copied along with the dust
        x0_,y0_,x1_,y1_,dy_=fill; q=P[y0_+dy_:y1_+dy_,x0_:x1_].copy(); e=np.zeros((y1_-y0_,x1_-x0_),np.float32); e[8:-8,8:-8]=1; e=bl(e,4)[...,None]; P[y0_:y1_,x0_:x1_]=P[y0_:y1_,x0_:x1_]*(1-e)+q*e
    bare=P.copy(); w1=np.zeros((H,W),np.float32); X0=int(x0*K)
    def strip(a,c,lim): # along the first axis is the line; what stands beside it takes its place, half from each side
        c=int(round(c)); n=half; r=np.arange(-n,n+1)
        for sgn in (1,):
            i=np.clip(c+r,0,a.shape[1]-1); L_=np.clip(c+r-(2*n+3),lim,a.shape[1]-1); R_=np.clip(c+r+(2*n+3),lim,a.shape[1]-1)
            if c-3*n-3<lim: L_=R_
            if c+3*n+3>a.shape[1]-1: R_=L_
            t=st(r/n,-.35,.35)[None,:,None]; s=a[:,L_]*(1-t)+a[:,R_]*t; f=np.clip((n-np.abs(r))/5.,0,1)[None,:,None]; a[:,i]=a[:,i]*(1-f)+s*f
    vis=lambda c,M_:c
    Vx=[(x+.5)*K for x,_ in V]; Hy=[(y+.5)*KY_ for y,_ in Hz]
    for y in Hy: b_=bare.transpose(1,0,2)[X0:]; strip(b_,y,0)
    for x in Vx: strip(bare,x,X0)
    if keep is not None: bare=bare*(1-keep[...,None])+P1*keep[...,None]
    # the light of the old one, wide, measured without the lines
    m=np.ones((h,w),np.float32)
    for x,_ in V: m[:,max(0,int(x*2)-3):int(x*2)+5]=0
    for y,_ in Hz: m[max(0,int(y*2)-3):int(y*2)+5]=0
    lo=cv2.resize(bare,(w,h),interpolation=cv2.INTER_AREA); r=(o-lo)*m[...,None]; r=bl(r,12)/(bl(m,12)+1e-3)[...,None]; bare=bare+cv2.resize(r,(W,H),interpolation=cv2.INTER_CUBIC)
    ink=np.median(np.concatenate([Bg[5:-5,int(round(x))] for x,_ in V if 3<x<316]),0); y,x=np.mgrid[0:H,0:W].astype(np.float32); core=np.zeros((H,W),np.float32); halo=core.copy()
    one=lambda d:np.exp(-(np.abs(d)/3.7)**3.0)
    for c in Vx: core=np.maximum(core,one(x-c)); halo=1-(1-halo)*(1-np.exp(-(np.abs(x-c)/9.)**1.3))
    for c in Hy: q=one(y-c)*(x>=X0-2); core=np.maximum(core,q); halo=1-(1-halo)*(1-np.exp(-(np.abs(y-c)/9.)**1.3)*(x>=X0-2))
    if keep is not None: core*=1-keep; halo*=1-keep
    a=(.26*halo)[...,None]; o_=bare*(1-a)+ink*a; c=(core*.92)[...,None]; return (o_*(1-c)+ink*c).clip(0,255),ink
INK=(152,240,184)
def spot(col,x,y,r,soft=1.6):
    Y,X=np.mgrid[0:H,0:W].astype(np.float32); d=np.hypot(X-x,Y-y); return np.clip((r-d)/soft+.5,0,1),d
class Text:
    "the writing of a picture: every lit point of 1995 belongs to a clean letter; made anew only when it changes"
    def __init__(s): s.key=None
    def __call__(s,m):
        k=m.tobytes()
        if k!=s.key:
            s.key=k; c=shape(m.astype(np.float32),24,1.5,3.0) if m.any() else np.zeros((H,W),np.float32); s.c=c; s.g=np.clip(bl(c,7)*1.15,0,1)*.30
        return s.c,s.g
def screens(a,b,out,stills=None):
    if a>=529:
        B_=np.median([raw(i) for i in range(533,548)],0).astype(np.float32); Bg=B_.copy(); Bg[30:53,63:87]=raw(530)[30:53,63:87]; C_,ink=screen(535,Bg,holes=[(74.8*K,41.4*KY_,64,0,112)]); full=raw(700).mean()
    else:
        Bg=np.median([raw(i) for i in range(472,481)],0).astype(np.float32); keep=np.zeros((H,W),np.float32)
        for x0,y0,x1,y1 in ((0,0,50.5,200),(199.5,132.5,262,145.6),(180,126,193.5,139),(198,134,200,139)): keep[int(y0*KY_):int(y1*KY_),int(x0*K):int(x1*K)]=1
        C_,ink=screen(500,Bg,51,keep=bl(keep,1.5),holes=[(103.5*K,34.5*KY_,48,96,0)],fill=(int(178*K),int(121*KY_),int(263*K),int(146.4*KY_),int(30*KY_))); full=None
    T=Text(); C_=C_.astype(np.float32); N={}
    if a>=529:
        # the thing itself: where and how large, from its red pixels
        q=raw(700); red=(q[...,2]>150)&(q[...,1]<120); yy,xx=np.where(red); cx,cy,r=(xx.mean()+.5)*K,(yy.mean()+.5)*KY_,np.sqrt(red.sum()*K*KY_/np.pi);  mk,d=spot(0,cx,cy,r); Rd=np.float32((8,46,236)); wq=raw(530)[int(yy.mean())-1:int(yy.mean())+2,int(xx.mean())-1:int(xx.mean())+2].reshape(-1,3); white=np.float32(np.median(wq,0)); print(Rd,white); wm,_=spot(0,cx,cy,r*.86,5.)
    def one(i):
        o=raw(i); f=C_.copy()
        if a>=529:
            p=o[int(yy.mean())-1:int(yy.mean())+2,int(xx.mean())-1:int(xx.mean())+2].mean((0,1)); u=float(np.clip((p[2]-p[1])/200,0,1)); lit=float(np.clip((p[1]-150)/50,0,1))*(1-u); dark=o.mean()/full
            glow=np.exp(-np.clip(d-r,0,None)/9)[...,None]; f+=(Rd-f)*glow*.22*u*(1-mk[...,None])
            f=f*(1-(mk*u)[...,None])+Rd*(mk*u)[...,None]*(1+.10*np.clip(1-d/r,0,1))[...,None]; f=f*(1-(wm*lit)[...,None])+white*(wm*lit)[...,None]
            m=(np.abs(o-np.float32(INK)).max(2)<3) if dark>.97 else (N['m'] if 'm' in N else np.zeros((200,320),bool)); N['m']=m
            c,g=T(m); f=f*(1-g[...,None])+np.float32((112,192,136))*g[...,None]; f=f*(1-c[...,None])+np.float32(INK)*c[...,None]; dark=min(1,dark) if dark<.97 else 1; f*=dark
        else:
            q=o[31:38,100:107]-Bg[31:38,100:107]; u=float(np.clip(np.sort(q[...,1].ravel())[-9:].mean()/62,0,1)); N.setdefault('v',[]).append((i,round(u,2)))
            if u>.03: m_,_=spot(0,103.9*K,34.9*KY_,11.5,6.); f=f*(1-(m_*u)[...,None])+np.float32((150,226,182))*(m_*u)[...,None]
        return f.clip(0,255).astype(np.uint8)
    if stills: return [one(i) for i in stills]
    p=writer(out); k=None
    for i in range(a,b):
        q=one(i).tobytes(); p.stdin.write(q); p.stdin.write(q)
    done(p,out); print(N.get('v'))
if __name__=='__main__' and len(sys.argv)>1: screens(472,529,'part2/03_0472'); screens(529,942,'part2/04_0529')
elif __name__=='__main__':
    print([(i,raw(i)[31:35,72:76].mean((0,1)).astype(int).tolist()) for i in (529,530,531,533,536,540,545,549,600,747,890,894,897,900,906,909,912,918,921,928)])
    d=np.abs(raw(500)-raw(474)).max(2); yy,xx=np.where(d>12); print('new spot',xx.min(),xx.max(),yy.min(),yy.max(),[(i,int(raw(i)[yy,xx,1].mean())) for i in range(480,529,2)])
    V=screens(529,942,'',[530,640,880,915]); V+=screens(472,529,'',[474,506]); I=[530,640,880,915,474,506]; cv2.imwrite('/tmp/a.jpg',np.vstack([np.hstack([np.vstack([cv2.resize(raw(I[j]).astype(np.uint8),(1000,750),interpolation=0),cv2.resize(V[j],(1000,750),interpolation=2)]) for j in g]) for g in ((0,1,2),(3,4,5))]),[1,92])
