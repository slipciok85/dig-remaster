"from the films to what the game plays: walks and runs that close, with a beginning and an end"
import sys; sys.path.insert(0,'/home/claude/work/drawn')
import numpy as np,cv2,mid
from canon import Clip,FX,FY
from ana import contacts
_clips={}
def clip(f,p,s):
    if (f,p,s) not in _clips: _clips[f,p,s]=Clip(f,p,s)
    return _clips[f,p,s]
def box(*C): return min(c.x0 for c in C),min(c.y0 for c in C),max(c.x0+c.D.shape[2] for c in C),max(c.y0+c.D.shape[1] for c in C)
def put(q,x0,y0,b):
    "the same picture in a larger frame"
    o=np.zeros((b[3]-b[1],b[2]-b[0],4),np.uint8); x,y=x0-b[0],y0-b[1]; o[y:y+q.shape[0],x:x+q.shape[1]]=q; return o
def sample(c,T,limit=1500,b=None):
    "the drawings of a clip at the moments T (frames of the film)"
    T=np.asarray(T,float); J=[]; how=[]
    for t in T:
        k=int(np.clip(np.searchsorted(c.t,t,'right')-1,0,len(c.t)-1)); n=min(k+1,len(c.t)-1); u=0 if n==k else float(np.clip((t-c.t[k])/(c.t[n]-c.t[k]),0,1))
        if u<.07: how.append((k,None))
        elif u>.93: how.append((n,None))
        else: how.append((None,len(J))); J.append((c.D[k],c.D[n],u))
    R=mid.between(J); S=list(mid.score); out=[]; bad=[]
    for i,(k,j) in enumerate(how): out.append(c.D[k] if j is None else R[j]); bad.append(0. if j is None else S[j])
    out=hold(out,bad,limit); return [put(q,c.x0,c.y0,b) for q in out] if b else out
def hold(o,bad,limit):
    "a smeared one gives way to its neighbour"
    ok=[i for i,v in enumerate(bad) if v<=limit]; r=list(o); hold.count=len(o)-len(ok)
    for i,v in enumerate(bad):
        if v>limit and ok: r[i]=o[min(ok,key=lambda k:(abs(k-i),k))]
    return r
def morph(A,B,w,limit=1500):
    "from each of A to the one of B beside it, w how far"
    J=[];how=[]
    for a,b,u in zip(A,B,w):
        if u<.04: how.append(a)
        elif u>.96: how.append(b)
        else: how.append(len(J)); J.append((a,b,float(u)))
    R=mid.between(J); S=list(mid.score); o=[h if not isinstance(h,int) else R[h] for h in how]; return hold(o,[0. if not isinstance(h,int) else S[h] for h in how],limit)
def far(a,b): from_=cv2.resize(a.astype(np.float32)*(a[...,3:]/255.),None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA); to=cv2.resize(b.astype(np.float32)*(b[...,3:]/255.),None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA); return float(np.abs(from_-to).mean())
def at(c,t): return c.D[int(np.abs(c.t-t).argmin())]
def beats(c,lo=.45): return contacts(c.J if c.s!='x' else c.J,c.s,lo)
def loop(c,n,early,first='L',late=1e9,limit=1500,verbose=True):
    """one cycle, n drawings, beginning when the left foot comes down. -> drawings, (t0, t1, t2) the moments of the three contacts"""
    E=beats(c); best=None
    for i in range(len(E)-2):
        a,m,z=E[i],E[i+1],E[i+2]
        if a[1]!=first or z[1]!=first or a[0]<early or z[0]>late: continue
        d=far(at(c,a[0]),at(c,z[0]))+.3*abs((m[0]-a[0])/(z[0]-a[0])-.5)
        if best is None or d<best[0]: best=(d,a[0],m[0],z[0])
    d,t0,t1,t2=best; ph=np.arange(n)/n; T=time_of(ph,(t0,t1,t2)); A=sample(c,T,limit); held=hold.count
    # the end goes over into what came before the beginning
    w=np.clip((ph-.70)/.30,0,1); w=w*w*(3-2*w); k=np.flatnonzero(w>0); B=sample(c,T[k]-(t2-t0),limit); G=morph([A[i] for i in k],B,w[k],limit)
    for i,g in zip(k,G): A[i]=g
    if verbose: print('   loop %s %s %s: contacts %.1f %.1f %.1f, closes to %.2f, held %d'%(c.film,c.p,c.s,t0,t1,t2,d,held),flush=True)
    return A,(t0,t1,t2)
def time_of(ph,t): ph=np.asarray(ph,float); return np.where(ph<.5,t[0]+(t[1]-t[0])*2*ph,t[1]+(t[2]-t[1])*(2*ph-1))
