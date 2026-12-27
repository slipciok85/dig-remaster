"the movie with the arm: the container is one firm thing before a place that stands still"
from render import *
import render
def firm(T,k,i,sift=cv2.SIFT_create(4000,contrastThreshold=.01)):
    "one firm movement of what is not at rest: where in the key"
    if i==k: return np.zeros((h,w,2),np.float32)
    a,da=T.sf.setdefault(k,None) or T.sf.__setitem__(k,sift.detectAndCompute(T.E[k],None)) or T.sf[k]; b,db=T.sf.get(i) or T.sf.__setitem__(i,sift.detectAndCompute(T.E[i],None)) or T.sf[i]
    m=cv2.BFMatcher().knnMatch(db,da,k=2); p=[(b[x.queryIdx].pt,a[x.trainIdx].pt) for x,y in m if x.distance<.8*y.distance]; p=np.float32([q for q in p if np.hypot(q[0][0]-q[1][0],q[0][1]-q[1][1])>3.5])
    if len(p)<12: return None
    H_,ok=cv2.findHomography(p[:,0],p[:,1],cv2.RANSAC,2.5)
    if H_ is None or ok.sum()<10: return None
    print('firm',k,i,len(p),int(ok.sum()),flush=True)
    q=cv2.perspectiveTransform(np.dstack([XX,YY]).reshape(-1,1,2),H_).reshape(h,w,2); return (q-np.dstack([XX,YY])).astype(np.float32)
def make(a=0,b=76):
    T=Track('pigout',[34,41,48,55,61,68],30,76); T.sf={}; P={k:painted('p%d'%k) for k in (0,34,41,48,55,61,68)}; Z=np.zeros((h,w,2),np.float32); X={}
    T.S[0]=smooth(lowpic('pigout',0))
    for i in range(36,66):
        L=[(68,Z),(34,Z)]
        for k in (41,48,55,61):
            if abs(i-k)<=9 and not(k==61 and i<56):
                f=firm(T,k,i)
                if f is not None: L.append((k,f))
        L+=[(k,T.F[k,i]) for k in (34,41,48,55,61,68) if (k,i) in T.F]; X[i]=L
    return T,P,X
def frame(T,P,X,i,half=False):
    L=X[i]; J=dict() 
    S=T.S[i].astype(np.float32); C=[]
    for n,(k,f) in enumerate(L):
        d=cv2.absdiff(bl(warp(T.S[k],f).astype(np.float32),1.6),bl(S,1.6)).max(2); m=((XX+f[...,0]<0)|(YY+f[...,1]<0)|(XX+f[...,0]>w-1)|(YY+f[...,1]>h-1)); e=cv2.blur(d,(7,7))+.5*d+np.clip(warp(trust('pigout',k,P[k]),f)-14,0,60)*.9+m*90+bl(torn(f),1)+abs(i-k)*.25; C.append(e)
    C=np.stack(C); 
    # one of them for every spot, in pieces as large as possible
    C=np.stack([bl(c,2.2) for c in C]); w_=np.exp(-(C-C.min(0))/2.2); w_/=w_.sum(0); out=np.zeros((H,W,3),np.float32); tot=np.zeros((H,W,1),np.float32); y,x=np.mgrid[0:H,0:W].astype(np.float32)
    for n,(k,f) in enumerate(L):
        if w_[n].max()<.05: continue
        F=cv2.resize(f,(W,H),interpolation=cv2.INTER_LINEAR); c=cv2.resize(w_[n].astype(np.float32),(W,H))[...,None]; out+=c*cv2.remap(P[k],x+F[...,0]*W/w,y+F[...,1]*H/h,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); tot+=c
    out/=tot+1e-6; lo=cv2.resize(out,(w,h),interpolation=cv2.INTER_AREA); r=S-lo; out+=cv2.resize(bl(r,11.),(W,H)); bad=C.min(0); b=np.clip((bad-34)/16,0,1).astype(np.float32); b=cv2.resize(bl(b,2.5),(W,H))[...,None]
    if b.max()>.03: out=out*(1-b)+cv2.resize(cv2.bilateralFilter(T.S[i],9,40,7),(W,H),interpolation=cv2.INTER_CUBIC)*b
    return out.clip(0,255).astype(np.uint8),b.mean()
if __name__=='__main__' and len(sys.argv)<2:
    T,P,X=make(); V=[]
    for i in range(38,64,2): o,b=frame(T,P,X,i); print(i,round(float(b),3),flush=True); V.append(cv2.resize(o,(640,480),interpolation=3))
    V=V[:12]; cv2.imwrite('/tmp/c.jpg',np.vstack([np.hstack(V[k:k+4]) for k in (0,4,8)]),[1,90])
def film_all():
    T,P,X=make(); p=subprocess.Popen(f'ffmpeg -loglevel error -y -f rawvideo -pix_fmt bgr24 -s {W}x{H} -r 30 -i - -c:v libx264 -preset veryfast -crf 13 -pix_fmt yuv420p -threads 1 part/14b.tmp.mp4',shell=True,stdin=subprocess.PIPE)
    c=cv2.VideoCapture('part/14.mp4')
    for n in range(152):
        ok,q=c.read(); i=n//2
        if 36<=i<66: q=frame(T,P,X,i)[0] if n%2==0 else last
        last=q; p.stdin.write(q.tobytes())
    p.stdin.close(); p.wait(); os.replace('part/14b.tmp.mp4','part/14b.mp4')
if len(sys.argv)>1 and sys.argv[1]=='film': film_all()
