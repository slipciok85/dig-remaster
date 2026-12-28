"how a creature turns into its next picture, as the shader does it; and how ragged that gets"
from data import *
B=Beasts(); F=4
def painted(pose,box,f=F):
    "premultiplied RGBA, f pixels for one of the game"
    x0,y0,x1,y1=box; out=np.zeros(((y1-y0)*f,(x1-x0)*f,4),np.float32); fine=pose['kind']>>8 if pose['kind']>255 else 8
    for a,ax,ay,sc,fl,cut in pose['parts']:
        q=B.art(a).astype(np.float32); h,w=q.shape[:2]; h2=max(1,int(h*sc+.5)); w2=max(1,int(w*sc+.5)); 
        if fl: q=q[:,::-1]
        if cut>0: q=q[:max(1,int(min(h2,cut)/sc+.5))]; h2=min(h2,cut)
        W,H=max(1,round(w2*f/fine)),max(1,round(h2*f/fine)); q=cv2.resize(q,(W,H),interpolation=cv2.INTER_AREA if W<q.shape[1] else cv2.INTER_LINEAR)
        X,Y=round((ax-x0)*f),round((ay-y0)*f); u0,v0=max(0,-X),max(0,-Y); u1,v1=min(W,out.shape[1]-X),min(H,out.shape[0]-Y)
        if u1<=u0 or v1<=v0: continue
        s=q[v0:v1,u0:u1]; d=out[Y+v0:Y+v1,X+u0:X+u1]; d[:]=s+d*(1-s[...,3:]/255)
    return out
def fieldof(z,share=1.0):
    "movement in pixels of the game for every two of them, and where it is not known"
    q,e,on=z['q'],z['e'],z['on']; d=((e>46)&on); bad=d.sum()/max(1,on.sum()); return q.astype(np.float32)/4,cv2.dilate(d.astype(np.uint8),np.ones((3,3),np.uint8)).astype(np.float32),bad
def up(m,h,w,f=F):
    "bilinear, as measuredWay() and the texture do it"
    yy,xx=np.mgrid[0:h,0:w].astype(np.float32); return cv2.remap(m,((xx+.5)/f-1)/2,((yy+.5)/f-1)/2,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
ss=lambda a,b,v:(lambda u:u*u*(3-2*u))(np.clip((v-a)/(b-a),0,1))
def between(A,C,m,doubt,t,f=F):
    h,w=A.shape[:2]; l=up(doubt,h,w,f); M=up(m,h,w,f)*(1-l)[...,None]*f; T=t*(1-l)+float(t>=.5)*l; yy,xx=np.mgrid[0:h,0:w].astype(np.float32)
    a=cv2.remap(A,xx-T*M[...,0],yy-T*M[...,1],cv2.INTER_LINEAR); b=cv2.remap(C,xx+(1-T)*M[...,0],yy+(1-T)*M[...,1],cv2.INTER_LINEAR)
    one=ss(.35,.65,np.abs(a[...,3]-b[...,3])/255); col=lambda q:q[...,:3]/np.maximum(q[...,3:],2.55); d=np.linalg.norm(col(a)-col(b),axis=-1); s=T+(ss(.46,.54,T)-T)*ss(.05,.16,d)
    return a*((1-s)*(1-one)+(T<=.5)*one)[...,None]+b*(s*(1-one)+(T>=.5)*one)[...,None]
def outline(q):
    m=(cv2.resize(q[...,3],None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)>127).astype(np.uint8); c,_=cv2.findContours(m,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE); n=sum(1 for k in c if 3<len(k)<24); return sum(cv2.arcLength(k,True) for k in c),n,int(m.sum())
def show(q,bg=60): return (q[...,:3]+bg*(1-q[...,3:]/255)).clip(0,255).astype(np.uint8)
def load(f):
    z=np.load(f); c,a,b=os.path.basename(f)[:-4].split('_'); c=int(c); return z,c,a,b
short={}
for (c,a) in pic: short[c,a[:12]]=a
def pair(f):
    z,c,a,b=load(f); qa,qb=pic[c,short[c,a]],pic[c,short[c,b]]; ia,ib=B.by.get((c,key32(c,qa))),B.by.get((c,key32(c,qb)))
    if ia is None or ib is None: return None
    gh,gw=z['on'].shape; x0,y0=int(z['ox']),int(z['oy']); box=(x0,y0,x0+gw*2,y0+gh*2); return z,c,B.p[ia],B.p[ib],box
if __name__=='__main__':
    R=[]; fs=sorted(glob.glob('/home/claude/work/side/ways/*.npz'))
    part,parts=(int(sys.argv[1]),int(sys.argv[2])) if len(sys.argv)>2 else (0,1)
    for n,f in enumerate(fs):
        if n%parts!=part: continue
        P=pair(f)
        if P is None: continue
        z,c,pa,pb,box=P; A,C=painted(pa,box),painted(pb,box); m,l,bad=fieldof(z)
        if bad>.30: R.append((f,c,pa['kind']&255,None)); continue
        oa,ob=outline(A),outline(C); r=[]
        for t in (.3,.49,.51,.7):
            o=outline(between(A,C,m,l,t)); ref=max(oa[0],ob[0]); r.append(((o[0]-ref)/max(40,ref),o[1]-max(oa[1],ob[1]),o[2]/max(1,(oa[2]+ob[2])/2)))
        R.append((f,c,pa['kind']&255,r))
    pickle.dump(R,open(f'/tmp/rag{part}.pkl','wb')); print(len(R))
