# the outline of somebody before his pack, followed through a film: along the normals of the last place the darkest line that runs smoothly
import numpy as np,cv2
def dense(P,step=2.0):
    P=np.asarray(P,float); d=np.r_[0,np.cumsum(np.hypot(*np.diff(P,axis=0).T))]; n=max(2,int(round(d[-1]/step))+1); u=np.linspace(0,d[-1],n); return np.stack([np.interp(u,d,P[:,0]),np.interp(u,d,P[:,1])],1)
def smooth(a,k=5):
    w=np.hanning(k+2)[1:-1]; w/=w.sum(); m=k//2; b=np.pad(a,((m,m),(0,0)),'edge'); return np.stack([np.convolve(b[:,i],w,'valid') for i in range(2)],1)
def normals(P,out):
    T=np.gradient(P,axis=0); N=np.stack([T[:,1],-T[:,0]],1)*out; return N/np.maximum(np.hypot(*N.T),1e-6)[:,None]
def snap(g,P,out,reach=6.0,stiff=.35,far=.018,fine=.5,light=.25,clear=.3):
    "g: grey picture, outside the figure white. Returns the line, laid on the ink"
    N=normals(P,out); s=np.arange(-reach,reach+1e-6,fine); X=P[:,None,0]+N[:,None,0]*s; Y=P[:,None,1]+N[:,None,1]*s; I=cv2.remap(g,X.astype(np.float32),Y.astype(np.float32),cv2.INTER_LINEAR,borderValue=255)/255.
    k=int(round(3/fine)); inner=np.pad(I,((0,0),(k,0)),'edge')[:,:-k] # what lies three points further inside is his suit: light
    outer=np.pad(I,((0,0),(0,k)),'edge')[:,k:]; C=I+light*(1-inner)+clear*(1-outer)+far*np.abs(s)/1.0; n,m=C.shape; D=C.copy(); B=np.zeros((n,m),int); w=3
    for i in range(1,n):
        best=np.full(m,1e9); arg=np.zeros(m,int)
        for d in range(-w,w+1):
            c=np.roll(D[i-1],d)+stiff*(abs(d)*fine)**2
            if d>0: c[:d]=1e9
            if d<0: c[d:]=1e9
            b=c<best; best[b]=c[b]; arg[b]=(np.arange(m)-d)[b]
        D[i]+=best; B[i]=arg
    j=int(np.argmin(D[-1])); J=np.zeros(n,int)
    for i in range(n-1,-1,-1): J[i]=j; j=B[i,j] if i else j
    o=s[J]; return P+N*o[:,None],C[np.arange(n),J].mean()
def ending(P,end):
    "the line goes on, or stops, where it always ends: end = (0 or 1, value)"
    a,v=end; s=np.sign(P[-1,a]-P[0,a]); i=np.nonzero((P[:,a]-v)*s>=0)[0]
    if len(i) and i[0]>3: return dense(P[:i[0]+1])
    d=P[-1]-P[-6]; d/=max(np.hypot(*d),1e-6); n=(v-P[-1,a])/d[a] if abs(d[a])>.15 else 0; return dense(np.vstack([P,P[-1]+d*np.clip(n,0,16)])) if n>1 else P
def follow(G,P0,out,end=None,guess=None,start=None,**k):
    flip=lambda P,e:ending(P[::-1],e)[::-1] if e else P
    "through all pictures, from the first one forward and, as the film closes, from the last one back to the middle"
    n=len(G); R=[None]*n; Q=np.zeros(n); first=dense(P0); 
    for _ in range(3): first,c=snap(G[0],first,out,reach=8 if _==0 else 4,**k); first=dense(smooth(first)); first=ending(first,end) if end else first; first=dense(flip(first,start))
    m=len(first); R[0]=first; Q[0]=c; half=n//2
    def run(order,first_):
        p=first_; v=np.zeros_like(p)
        for i in order:
            q,c=snap(G[i],p+.6*v if guess is None else first+guess[i],out,**k); q=smooth(q,3); u=dense(q); u=ending(u,end) if end else u; u=dense(flip(u,start)); u=np.stack([np.interp(np.linspace(0,1,m),np.linspace(0,1,len(u)),u[:,z]) for z in (0,1)],1); v=.5*v+.5*(u-p); p=u; R[i]=u; Q[i]=c
    run(range(1,half+1),first); last,c=snap(G[n-1],first,out,reach=8,**k); last=dense(smooth(last,3)); last=np.stack([np.interp(np.linspace(0,1,m),np.linspace(0,1,len(last)),last[:,z]) for z in (0,1)],1); R[n-1]=last; Q[n-1]=c; run(range(n-2,half,-1),last); return R,Q
