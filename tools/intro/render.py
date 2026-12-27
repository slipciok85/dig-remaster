"""the painted film: every frame of the old movie is made of the painted key pictures around it, moved to where everything is in that frame,
with the light of that frame.  python render.py NAME FIRST LAST OUT [step]"""
import sys,os,cv2,numpy as np,pickle
from shots import movie,pic
import keys as KY, nn, subprocess
cv2.setNumThreads(1); W,H=1440,1080; w,h=640,400; Q=pickle.load(open('/home/claude/work/intro/keys.pkl','rb')); bl=lambda a,s:cv2.GaussianBlur(a,(0,0),s)
SHEET={}
def painted(k):
    for n,c in enumerate(Q):
        for kk,x,y,ww,hh in c:
            if kk==k:
                f=f'/home/claude/work/intro/got/k{n+1:02}.png'
                if not os.path.exists(f): return None
                if n not in SHEET: SHEET.clear(); SHEET[n]=cv2.imread(f)
                return cv2.resize(SHEET[n][y+3:y+hh-3,x+3:x+ww-3],(W,H),interpolation=cv2.INTER_CUBIC)
def lowpic(n,i): k=('p%d'%i) if n=='pigout' else i; return KY.clean(k)
def smooth(a): # without the dots of the few colours
    b=cv2.resize(a,(w,h),interpolation=cv2.INTER_CUBIC); return cv2.bilateralFilter(bl(b,1.1),7,26,4)
gray=lambda a:cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
clahe=cv2.createCLAHE(3.0,(8,5))
YY,XX=np.mgrid[0:h,0:w].astype(np.float32)
def warp(a,f,W_=None):
    if W_ is None: return cv2.remap(a,XX+f[...,0],YY+f[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
class Track:
    "from every frame between two keys to these keys: where in the key is what is seen here"
    def __init__(s,name,ks,a,b,x=None,y=None):
        s.name,s.ks=name,ks; s.d=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); s.d.setUseSpatialPropagation(True); s.d.setFinestScale(1); s.S={i:smooth(lowpic(name,i)) for i in range(a,b)}; s.E={i:clahe.apply(gray(v)) for i,v in s.S.items()}; s.F={}
        for k in ks:
            f=np.zeros((h,w,2),np.float32); s.F[k,k]=f
            for r in (range(k+1,b),range(k-1,a-1,-1)):
                g=f.copy(); last=k
                for i in r:
                    if any(min(k,i)<o<max(k,i) for o in ks) and abs(i-k)>0 and sum(min(k,i)<o<max(k,i) for o in ks)>0: break
                    st=s.d.calc(s.E[i],s.E[last],None); g=st+cv2.remap(g,XX+st[...,0],YY+st[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
                    g=s.d.calc(s.E[i],s.E[k],g.astype(np.float32).copy()); s.F[k,i]=g; last=i
    def error(s,k,i,f):
        d=np.abs(warp(s.S[k],f).astype(np.float32)-s.S[i].astype(np.float32)).max(2); d=np.abs(cv2.absdiff(bl(warp(s.S[k],f).astype(np.float32),2.5),bl(s.S[i].astype(np.float32),2.5))).max(2)*.6+bl(d,2)*.6
        m=((XX+f[...,0]<-3)|(YY+f[...,1]<-3)|(XX+f[...,0]>w+2)|(YY+f[...,1]>h+2)).astype(np.float32); return d+bl(m,3)*80
TRUST={}
def trust(name,k,p):
    "where the painter has changed something: how far his picture is from the old one, in its own places"
    if (name,k) not in TRUST:
        a=cv2.resize(p,(w,h),interpolation=cv2.INTER_AREA).astype(np.float32); b=smooth(lowpic(name,k)).astype(np.float32); a+=bl(b,40)-bl(a,40); TRUST[name,k]=bl(np.abs(bl(a,2.2)-bl(b,2.2)).max(2),1.5)
    return TRUST[name,k]
def torn(f):
    "where the way changes from one spot to the next more than anything that is firm would do"
    c=[cv2.Sobel(f[...,j],cv2.CV_32F,x,y,ksize=3)/8 for j in (0,1) for x,y in ((1,0),(0,1))]; g=np.sqrt(sum(q*q for q in c)); return np.clip((cv2.blur(g,(9,9))-.16)/.22,0,1.6)*34
def compose(T,P,i,half=False):
    "i, or the moment between i and i+1"
    A=[]; 
    for k in T.ks:
        if (k,i) not in T.F or P[k] is None: continue
        f=T.F[k,i]; e=T.error(k,i,f)+np.clip(warp(trust(T.name,k,P[k]),f)-14,0,60)*.9+torn(f)
        if half:
            if (k,i+1) not in T.F: continue
            f2=T.F[k,i+1]; e=np.maximum(e,T.error(k,i+1,f2)); f=(f+f2)/2
        t=i+.5*half; A.append((abs(t-k),k,f,e))
    A.sort(key=lambda q:q[0]); A=A[:2]
    if len(A)==2 and A[0][0]+A[1][0]>0: u=A[0][0]/(A[0][0]+A[1][0]); u=np.clip((u-.25)/.25*.5,0,.5); ww=[1-u,u] # the nearer one alone for a while
    else: ww=[1.]
    out=np.zeros((H,W,3),np.float32); tot=np.zeros((H,W,1),np.float32)
    for (d,k,f,e),u in zip(A,ww):
        c=(max(u,.004)*np.exp(-np.clip(e-5,0,90)/7)+1e-5).astype(np.float32); c=cv2.resize(bl(c,2),(W,H))[...,None]
        F=cv2.resize(f,(W,H),interpolation=cv2.INTER_CUBIC); F[...,0]*=W/w; F[...,1]*=H/h; y,x=np.mgrid[0:H,0:W].astype(np.float32)
        out+=c*cv2.remap(P[k],x+F[...,0],y+F[...,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); tot+=c
    out/=tot; bad=np.min([q[3] for q in A],0)
    old=T.S[i].astype(np.float32) if not half else (T.S[i].astype(np.float32)+T.S[i+1])/2
    # a fade is a matter of the whole picture
    lo=cv2.resize(out,(w,h),interpolation=cv2.INTER_AREA); g=(old.mean()+.4)/(lo.mean()+.4)
    if g<.85: out*=g
    # the light of this frame: wide where only the light changes, finer where the edge of a shadow runs
    lo=cv2.resize(out,(w,h),interpolation=cv2.INTER_AREA); r=old-lo; wide=bl(r,9.); near=bl(r,2.2); m=np.clip((np.abs(near-wide).max(2)-9)/12,0,1); m=bl(m.astype(np.float32),1.6)[...,None]; out+=cv2.resize(wide*(1-m)+near*m,(W,H),interpolation=cv2.INTER_CUBIC)
    # nothing is lighter or darker than anything near it was: a line that came along from somewhere else is seen best on black
    lo=cv2.resize(out,(w,h),interpolation=cv2.INTER_AREA); K9=np.ones((9,9),np.uint8); hi=cv2.dilate(old,K9); low=cv2.erode(old,K9); hi=bl(hi+5+.13*hi,2); low=bl(low*.86-8,2); out=np.minimum(out,cv2.resize(hi,(W,H))); out=np.maximum(out,cv2.resize(low,(W,H)))
    # what is still wrong is taken from the old picture, as fine as the network of the game makes it
    lo=cv2.resize(out,(w,h),interpolation=cv2.INTER_AREA); d=np.abs(bl(lo,.9)-bl(old,.9)).max(2); d=cv2.dilate(d.astype(np.float32),np.ones((3,3))); b=np.maximum(np.clip((d-24)/18,0,1),np.clip((bad-22)/14,0,1)); b=bl(b.astype(np.float32),2.)[...,None]; b=cv2.resize(b,(W,H))[...,None]
    if half and b.mean()>.012: return None,d # too much of it cannot be known between two frames
    if b.max()>.03: out=out*(1-b)+soft(T.name,i,old)*b
    return out.clip(0,255).astype(np.uint8),d
FINE={}
def fine(name,i,big=1):
    a=lowpic(name,i); k=(a.tobytes(),big)
    if k not in FINE:
        if len(FINE)>40: FINE.pop(next(iter(FINE)))
        FINE[k]=cv2.resize(nn.up(a,big),(W,H),interpolation=cv2.INTER_CUBIC)
    return FINE[k].astype(np.float32)
def soft(name,i,old):
    "the network's picture with the light of the old one: on a thing of a few pixels it makes white blots"
    q=fine(name,i,1); lo=cv2.resize(q,(w,h),interpolation=cv2.INTER_AREA); z=cv2.resize(bl(np.clip((np.abs(bl(lo,1.)-bl(old,1.)).max(2)-10)/22,0,1),1.5),(W,H))[...,None]; q=q+cv2.resize(bl(old,1.2)-bl(lo,1.2),(W,H),interpolation=cv2.INTER_CUBIC)
    hi=bl(cv2.dilate(old,np.ones((3,3),np.uint8))+4,1); q=np.minimum(q,cv2.resize(hi,(W,H))); return q*(1-z)+cv2.resize(old,(W,H),interpolation=cv2.INTER_CUBIC)*z
PLAN=[('sq1',0,194,[0,121,133,157,169,182,194]),('sq1',194,352,[194,254,266,278,303,315,327,351]),('sq1',352,472,[372,451]),('sq1',472,529,[500]),('sq1',529,942,[535]),('sq1',942,1081,None),
('sq1',1081,1647,[1105,1449,1474,1498,1548,1572,1597,1621,1646]),('sq1',1647,2345,None),('sq1',2345,2645,[2345,2431,2459,2474,2488,2502,2516,2531,2588,2631]),('sq1',2645,2846,[2645,2716,2774,2802,2831,2845]),
('sq1',2846,3228,None),('sq1',3228,3392,[3228,3241,3268,3307,3321,3334,3347,3374,3387]),('sq1',3392,3538,[3400,3440,3493,3519,3533]),('sq1',3538,3772,[3586,3599,3625,3652,3678,3718,3745,3771]),('pigout',0,76,[0,7,14,20,34,41,48,55,61,68])]
def writer(f): return subprocess.Popen(f'ffmpeg -loglevel error -y -f rawvideo -pix_fmt bgr24 -s {W}x{H} -r 30 -i - -c:v libx264 -preset veryfast -crf 13 -pix_fmt yuv420p -threads 1 {f}.tmp.mp4',shell=True,stdin=subprocess.PIPE)
def done(p,f): p.stdin.close(); p.wait(); os.replace(f+'.tmp.mp4',f+'.mp4')
def pieces(n):
    name,a,b,ks=PLAN[n]; cut=sorted(set(c for c in [a]+list((ks or [])[1:-1])+[b] if a<=c<=b)); G=[]; most=110 if ks else 60
    for x,y in zip(cut,cut[1:]):
        while y-x>most+20: G.append((x,x+most)); x+=most
        G.append((x,y))
    return G
def film(n):
    name,a,b,ks=PLAN[n]; os.makedirs('part',exist_ok=True); P={}
    for x,y in pieces(n):
        f=f'part/{n:02}_{x:04}'
        if os.path.exists(f+'.mp4') or os.path.exists(f+'.lock'): continue
        open(f+'.lock','w').close(); p=writer(f)
        if ks is None:
            for i in range(x,y): q=fine(name,i).astype(np.uint8).tobytes(); p.stdin.write(q); p.stdin.write(q)
        else:
            near=[k for k in ks if x<=k<=y] or []; lo=[k for k in ks if k<x][-1:]; hi=[k for k in ks if k>y][:1]; use=sorted(set((lo if not any(k<=x for k in near) else [])+near+(hi if not any(k>=y for k in near) else []))); s,e=min(use+[x]),max(use+[y-1])+1; e=max(min(max(e,y+1),max(b,s+1)),max(use)+1)
            T=Track(name,use,s,e,x,y)
            for k in list(P):
                if k not in use: del P[k]
            for k in use:
                if k not in P: P[k]=painted(('p%d'%k) if name=='pigout' else k)
            for i in range(x,y):
                q,_=compose(T,P,i); p.stdin.write(q.tobytes()); z=None
                if i+1<b and any((k,i+1) in T.F for k in use): z,_=compose(T,P,i,True)
                p.stdin.write((q if z is None else z).tobytes())
        done(p,f); os.remove(f+'.lock'); print(n,x,y,flush=True)
if __name__=='__main__':
    for n in map(int,sys.argv[1:]): film(n)
