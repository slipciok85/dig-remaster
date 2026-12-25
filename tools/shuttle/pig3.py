# my own tool carrier as a small body of flat plates, seen from where the camera of the original stands
import numpy as np,cv2
src=cv2.imread('pig.png').astype(np.float32); K=2048/1200.
g=src[...,1]-np.maximum(src[...,0],src[...,2]); TA=np.clip(1-(g-25)/150,0,1); src[...,1]=np.minimum(src[...,1],np.maximum(src[...,0],src[...,2])+4)
HH=136.; YC=331.; LEN=.80 # shorter than on the drawing
ST=[(140,.60,.74),(275,1,1),(985,1,1),(1125,.50,.54),(1155,.38,.42)] # place along it, height, depth
OCT=[(-.60,-1),(.60,-1),(1,-.42),(1,.60),(.70,1),(-.70,1),(-1,.60),(-1,-.42)] # z, y (down)
def off(x): return .30*HH if x==140 else 0.
def pt(x,s,d,o): return np.array([(x-640)*LEN,o[1]*HH*s+off(x),o[0]*HH*.92*d])
SEAT=668. # where along the roof the arm takes hold
def view(yaw,pitch,roll,W,H,scale,cx,cy,dist=1500.,ss=3,front=False,spot=None):
    'RGBA, premultiplied; scale = pixels per unit of the drawing'
    a,b,c=np.radians([yaw,pitch,roll]); Ry=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]); Rx=np.array([[1,0,0],[0,np.cos(b),-np.sin(b)],[0,np.sin(b),np.cos(b)]]); Rz=np.array([[np.cos(c),-np.sin(c),0],[np.sin(c),np.cos(c),0],[0,0,1]]); M=Rz@Rx@Ry
    def pr(p):
        q=(M@np.asarray(p,float).T).T; k=dist/(dist-q[...,2]); return np.stack([(cx+q[...,0]*k*scale)*ss,(cy+q[...,1]*k*scale)*ss],-1),q[...,2],k
    out=np.zeros((H*ss,W*ss,4),np.float32); F=[]
    ink=np.float32([74,62,54])
    def tube(p,q,r,col):
        P,z,k=pr(np.array([p,q])); F.append((z.mean()+2,'t',P,float(np.mean(r*k*scale*ss)),col))
    def face(ps,tex,col,bias=0,lit=1.):
        ps=np.array(ps); P,z,k=pr(ps); 
        n=np.roll(P,-1,0); area=float((P[:,0]*n[:,1]-P[:,1]*n[:,0]).sum())
        if area<=0: return
        F.append((z.mean()+bias,'f',P,tex,col*lit if tex is None else lit))
    top=np.float32([208,196,176]); dark=np.float32([92,66,46])
    for i in range(len(ST)-1):
        (x0,s0,d0),(x1,s1,d1)=ST[i:i+2]
        for j in range(8):
            o,q=OCT[j],OCT[(j+1)%8]; ps=[pt(x0,s0,d0,o),pt(x1,s1,d1,o),pt(x1,s1,d1,q),pt(x0,s0,d0,q)][::1]
            near=o[0]>.55 and q[0]>.55 and not (o[1]==-1 and q[1]==-1); tex=None
            if near: tex=np.float32([(x0,YC+o[1]*HH*s0+off(x0)),(x1,YC+o[1]*HH*s1+off(x1)),(x1,YC+q[1]*HH*s1+off(x1)),(x0,YC+q[1]*HH*s0+off(x0))])*K
            nose=i>=2; col=(np.float32([214,222,228]) if i==2 else np.float32([58,50,46])) if nose else (top if o[1]<0 and q[1]<0 else dark if o[1]>0 and q[1]>0 else np.float32([170,142,112]))
            face(ps,tex,col,0,1.0 if not near else 1.17 if o[1]<-.9 else .60 if q[1]>.9 else .90)
    face([pt(140,.70,.78,o) for o in OCT][::-1],None,np.float32([122,94,70])); face([pt(1155,.38,.42,o) for o in OCT],None,np.float32([44,38,36]))
    # the cage in front, with the foot rest
    G=np.float32([92,80,74])
    for z in (-84,84):
        L=[(150,-30),(62,-30),(40,-8),(40,118),(150,118)]
        for p,q in zip(L,L[1:]): tube(((p[0]-640)*LEN,p[1],z),((q[0]-640)*LEN,q[1],z),5.2,G)
        tube(((96-640)*LEN,-30,z),((96-640)*LEN,118,z),4.2,G)
    for x,y in ((62,-30),(40,118),(40,50)): tube(((x-640)*LEN,y,-84),((x-640)*LEN,y,84),5.2,G)
    fb=[(-22,-74),(60,-74),(60,74),(-22,74)]
    face([np.array([(x-640)*LEN,124,z]) for x,z in fb],None,np.float32([48,78,98])); face([np.array([(x-640)*LEN,124,z]) for x,z in fb][::-1],None,np.float32([34,52,66]))
    tube(((-22-640)*LEN,122,-74),((-22-640)*LEN,122,74),5.5,np.float32([40,120,165])); tube(((-22-640)*LEN,122,74),((60-640)*LEN,122,74),5,np.float32([60,60,60]))
    # rails on top
    for z in (-62,62):
        tube(((330-640)*LEN,-160,z),((1010-640)*LEN,-160,z),4.2,np.float32([134,120,108]))
        if z>0: F[-1]=F[-1]+(1,)
        for x in (350,680,985): tube(((x-640)*LEN,-158,z),((x-640)*LEN,-HH,z),4.2,G)
    if not front:
        q=lambda r,y,n=20,e=1.:[np.array([(SEAT-640)*LEN+r*np.cos(t),y,e*r*np.sin(t)]) for t in np.linspace(0,2*np.pi,n,endpoint=False)]
        face(q(74,-HH-1),None,np.float32([84,72,64]),400); face(q(74,-HH-1)[::-1],None,np.float32([84,72,64]),400)
    if spot is not None: spot.append(pr(np.array([[(SEAT-640)*LEN,-HH-4,0.]]))[0][0]/ss)
    tube(((1150-640)*LEN,-6,0),((1190-640)*LEN,-6,0),11,np.float32([150,142,136]))
    if front: F=[f for f in F if len(f)>5]
    F.sort(key=lambda f:f[0])
    for z,kind,P,t,col in [f[:5] for f in F]:
        m=np.zeros(out.shape[:2],np.uint8)
        if kind=='t':
            d=P[1]-P[0]; L=np.hypot(*d)+1e-6; n=np.array([-d[1],d[0]])/L; n=n if n[1]<0 else -n
            for w,c in ((t+2.2*ss*.8,ink),(t,col)):
                m[:]=0; cv2.line(m,tuple(np.int32(P[0]*16)),tuple(np.int32(P[1]*16)),255,max(1,int(round(w*2))),cv2.LINE_AA,4); a=(m/255.)[...,None]; out=np.dstack([c*a,a*255])+out*(1-a)
            m[:]=0; q=P+n*t*.35; cv2.line(m,tuple(np.int32(q[0]*16)),tuple(np.int32(q[1]*16)),255,max(1,int(round(t*.6))),cv2.LINE_AA,4); a=(m/255.)[...,None]*.75; out[...,:3]=(col*1.75).clip(0,255)*a+out[...,:3]*(1-a)
        else:
            Pf=np.float32(P); cv2.fillPoly(m,[np.int32(P*16)],255,cv2.LINE_AA,4); m=cv2.dilate(m,np.ones((2,2),np.uint8)); a=(m/255.)[...,None]
            if t is not None:
                h=cv2.getPerspectiveTransform(t,Pf[:4]); r=cv2.warpPerspective(TS,h,(W*ss,H*ss),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); c=(r*col).clip(0,255)
            else: c=np.broadcast_to(col,out.shape[:2]+(3,)).copy()
            out=np.dstack([c*a,a*255])+out*(1-a)
            if t is not None: cv2.polylines(out,[np.int32(P*16)],True,(96.,82.,72.,255.),1,cv2.LINE_AA,4)
            if t is None: cv2.polylines(out,[np.int32(P*16)],True,(*map(float,ink),255.),max(1,int(ss*1.1)),cv2.LINE_AA,4)
    # ink around the whole of it
    al=out[...,3].astype(np.uint8); n=int(ss*.8)*2+1; big=cv2.dilate(al,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))).astype(np.float32)[...,None]/255; b0=out[...,3:]/255; e=np.clip(big-b0,0,1); out=np.dstack([out[...,:3]+ink*e,(b0+e)*255])
    return cv2.resize(out,(W,H),interpolation=cv2.INTER_AREA)
# colours without the green around, so that nothing of it comes in at the rims
w=TA**2; TS=np.stack([cv2.GaussianBlur(src[...,c]*w,(0,0),9)/(cv2.GaussianBlur(w,(0,0),9)+1e-3) for c in range(3)],-1); TS=src*TA[...,None]+TS*(1-TA[...,None]); TS=cv2.GaussianBlur(TS,(0,0),1.6)
def quiet():
    global TS
    h=int(418*K); band=TS[h-60:h-20].mean((0,1)); low=TS[int(430*K):int(455*K)].mean((0,1)); m=np.zeros(TS.shape[0],np.float32); m[h:]=1; m=cv2.GaussianBlur(m[:,None],(1,1),0)[:,0,None] if 0 else m[:,None]
    TS=TS*(1+m[...,None]*(np.clip(band/low,1,2)-1)); lab=TS[...,2]-TS[...,0]; o=np.clip((lab-70)/40,0,1)[...,None]; TS=(TS*(1-o)+(TS.mean(2,keepdims=True)*np.float32([.80,.80,1.45]))*o)
quiet(); TS=TS.clip(0,255).astype(np.float32)
rng=np.random.default_rng(7)
def grime():
    h,w=TS.shape[:2]; n=sum(cv2.resize(rng.random((max(2,h//k),max(2,w//k))).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC)*a for k,a in ((160,.5),(60,.3),(22,.2)))-.5
    y=np.linspace(0,h/K,h)[:,None]; x=np.linspace(0,w/K,w)[None]; p=np.ones((h,w),np.float32)
    for a,b,g in ((140,265,.93),(265,503,1.03),(503,728,.95),(728,955,1.05)): p[:,int(a*K):int(b*K)]*=g
    low=np.clip((y-300)/170,0,1)**1.5; up=np.clip((255-y)/60,0,1)
    seam=cv2.GaussianBlur(np.clip(cv2.GaussianBlur(TS.mean(2),(0,0),9)-TS.mean(2),0,40),(0,0),7)/40
    streak=cv2.resize(rng.random((1,w//9)).astype(np.float32),(w,1),interpolation=cv2.INTER_CUBIC)**3
    return (p*(1+.16*n)*(1-.30*low)*(1+.07*up)*(1-.55*seam)*(1-.14*streak*np.clip((y-230)/200,0,1)))[...,None].astype(np.float32)
TS=(TS*grime()).clip(0,255)
if __name__=='__main__':
    import look5
    T=[]
    for i,(yaw,pitch,roll,sc) in {0:(24,-2,0,.325),16:(17,-6,-1,.33),34:(6,-9,-.5,.33),60:(-14,-10,1.5,.325)}.items():
        im,m=look5.room(5,i); xs=np.where(m[:,:330])[1]; x0={0:92,16:128,34:180,60:234}[i]; y0={0:50,16:28,34:24,60:30}[i]
        a=cv2.resize(im[y0:y0+42,x0:x0+92],None,fx=8,fy=9.6,interpolation=cv2.INTER_NEAREST)[...,::-1]
        v=view(yaw,pitch,roll,368,202,sc,184,101); b=np.full((202,368,3),(60,40,70),np.float32); b=v[...,:3]+b*(1-v[...,3:]/255); b=cv2.resize(b.clip(0,255).astype(np.uint8),(736,403),interpolation=cv2.INTER_CUBIC); T.append(np.vstack([a[:403],b]))
    cv2.imwrite('/tmp/v.png',np.vstack([np.hstack(T[:2]),np.hstack(T[2:])]))
