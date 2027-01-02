"""python3 follow.py [take ids] : the face of everybody in every film in which it can be seen: what is known, what lies between, and what looks like one of his three faces. Also whether his eyes are shut there -> tracked_all.pkl"""
import sys; sys.path.insert(0,'/home/claude/work/lips')
from base import *
import os,pickle,multiprocessing as mp
import table
from track import CR,A3,gray,mask_of,line_of,okay
cv2.setNumThreads(1)
TURN={9,10,11,12,13,14,20,21}
E=pickle.load(open('/home/claude/work/lips/eyes.pkl','rb'))
class Film:
    "the heads only"
    def __init__(s,T,t):
        s.t=t; s.h=t['J'][:,10]*(T.kx,T.ky); s.q=[None]*t['n']
        for i,c,a,x,y in T.heads(t): s.q[i]=(np.dstack([c,a]),x,y)
    def face(s,i,m,hide=True):
        d,x,y=s.q[i]; d=d.astype(np.float32); d[...,:3]*=d[...,3:]/255.; M=A3(m)@np.array([[1,0,x],[0,1,y],[0,0,1.]]); return cv2.warpAffine(d,M[:2].astype(np.float32),(FW,FH),flags=cv2.INTER_LINEAR)
def fit(R,F,j,m0,mask,size=5):
    G=gray(F.face(j,m0[:2])); W=np.eye(2,3,dtype=np.float32)
    try: cc,W=cv2.findTransformECC(R,G,W,cv2.MOTION_EUCLIDEAN,CR,mask,size); cc,W=cv2.findTransformECC(R,G,W,cv2.MOTION_AFFINE,CR,mask,size)
    except cv2.error: return -1,None
    return cc,np.linalg.inv(A3(W))@m0
def step(F,i,mi,j,mask,guess=None):
    R=gray(F.face(i,mi)); d=F.h[j]-F.h[i]; best=(-1,None)
    for m0 in ([guess] if guess is not None else [])+[A3(mi)@np.array([[1,0,-d[0]],[0,1,-d[1]],[0,0,1.]]),A3(mi)]:
        q=fit(R,F,j,m0,mask)
        if q[0]>best[0]: best=q
        if best[0]>.985: break
    return best
class Stand:
    "how he looks as he stands there, from the front, aslant and from the side"
    def __init__(s,T,p):
        s.ref=[T.find(p,0,v)[0] for v in range(3)]; s.face=[np.ascontiguousarray(face_of(T,s.ref[v],0).astype(np.float32)) for v in range(3)]; s.gray=[gray(f) for f in s.face]; s.mask=[mask_of(s.face[v],p,v) for v in range(3)]; s.head=[s.ref[v]['J'][0,10]*(T.kx,T.ky) for v in range(3)]; s.m=[A3(s.ref[v]['face'][0]) for v in range(3)]
        s.small=[]
        for v in range(3):
            k=s.mask[v]>0; y,x=np.nonzero(k); b=(x.min(),x.max()+1,y.min(),y.max()+1); q=cv2.resize(s.gray[v][b[2]:b[3],b[0]:b[1]],None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA); s.small.append((q.astype(np.float32),b))
        s.eyes=[]
        for v in range(3): # open and shut, as they look on his face
            e=E[PEOPLE[p],SIGHT[v]]; f=s.face[v][...,:3]; o=[]
            for k in (0,2):
                px=e['px'][k].astype(np.float32); h,w=px.shape[:2]; px=cv2.resize(px,(w//2,h//2),interpolation=cv2.INTER_AREA); g=f.copy(); X,Y=e['x'],e['y']; hh,ww=px.shape[:2]; a=px[...,4:]/255; g[Y:Y+hh,X:X+ww]=g[Y:Y+hh,X:X+ww]*(1-a)+px[...,:3]*a; o.append(cv2.GaussianBlur(g@np.float32((.3,.55,.15)),(0,0),1.2)[Y:Y+hh,X:X+ww])
            s.eyes.append((X,Y,ww,hh,o[0],o[1],a[...,0]))
    def find(s,F,j,v):
        "anywhere near his head, and turned by as much as 30 degrees"
        q,b=s.small[v]; best=(-1,None); d=F.h[j]-s.head[v]
        for deg in (0,-10,10,-20,20,-32,32):
            c,z=np.cos(np.radians(deg)),np.sin(np.radians(deg)); R=np.array([[1,0,64],[0,1,70],[0,0,1.]])@np.array([[c,-z,0],[z,c,0],[0,0,1]])@np.array([[1,0,-64],[0,1,-70],[0,0,1.]]); m=R@s.m[v]@np.array([[1,0,-d[0]],[0,1,-d[1]],[0,0,1.]])
            off=np.array([[1,0,30],[0,1,30],[0,0,1.]]); D,x,y=F.q[j]; D=D.astype(np.float32); D[...,:3]*=D[...,3:]/255.; M=off@m@np.array([[1,0,x],[0,1,y],[0,0,1.]]); g=gray(cv2.warpAffine(D,M[:2].astype(np.float32),(FW+60,FH+60))); g=cv2.resize(g,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA).astype(np.float32)
            r=cv2.matchTemplate(g,q,cv2.TM_CCOEFF_NORMED); _,top,_,at=cv2.minMaxLoc(r); top-=abs(deg)*.0015
            if top>best[0]: sh=np.array([[1,0,b[0]+30-2*at[0]],[0,1,b[2]+30-2*at[1]],[0,0,1.]]); best=(top,sh@m,deg)
        if best[0]<.5: return -1,None
        return fit(s.gray[v],F,j,best[1],s.mask[v])
def clear(f,stand,p,v):
    "nothing lies over his mouth and the skin around it: a hand, a tool"
    L=line_of(p,v); x0,x1,y0,y1=int(L[0,0]-5),int(L[-1,0]+7),int(L[:,1].min()-8),int(L[:,1].max()+11); a=cv2.GaussianBlur(f,(0,0),1.6)[y0:y1,x0:x1]; b=cv2.GaussianBlur(stand,(0,0),1.6)[y0:y1,x0:x1]
    k=(b[...,3]>250); k[6:-7,3:-5]=False # the mouth itself may be open
    if k.sum()<30: return True
    g=np.median((a[k][:,:3]+1)/(b[k][:,:3]+1),0)
    if (np.abs(g-1)>.42).any(): return False
    d=np.abs(a[...,:3]-b[...,:3]*g).max(-1); return float((d[k]>46).mean())<.24
def work(i):
    T=Takes(); t=T.T[i]; n=t['n']; p=t['person']; s0=min(t['sight'],2); good=t['good'].astype(bool) if t['good'] is not None else np.zeros(n,bool); F=Film(T,t); P=Stand(T,p); loop=t['kind'] in (0,1,15,2,3) or int(t['at'])&8 and t['kind']==17
    M=[t['face'][k].copy() if good[k] else None for k in range(n)]; S=np.full(n,s0); C=np.where(good,1.,0.)
    def spread():
        new=0
        for dir_ in (1,-1):
            for a in [k for k in range(n) if M[k] is not None]:
                j=(a+dir_)%n if loop else a+dir_
                if not 0<=j<n or M[j] is not None: continue
                k=a; m=A3(M[a]); prev=None; v=S[a]
                while 0<=j<n and M[j] is None:
                    cc,w=step(F,k,m[:2],j,P.mask[v],None if prev is None else prev@m)
                    if w is None or cc<.90 or not okay(w[:2],P.m[v][:2]): break
                    c2,w2=fit(P.gray[v],F,j,w,P.mask[v]) # it must still be his face, and there nothing in front of it
                    if w2 is None or c2<.74 or not okay(w2[:2],P.m[v][:2]): break
                    L=line_of(p,v); pts=np.c_[L,np.ones(4)].T; far=np.abs((np.linalg.inv(w)@pts-np.linalg.inv(w2)@pts)[:2]).max(); q=w2 if c2>.9 and far<4 else w if far<4 else None
                    if q is None or not clear(F.face(j,q[:2]),P.face[v],p,v): break
                    prev=q@np.linalg.inv(m); prev=(prev+np.eye(3))/2; m=q; M[j]=m[:2].copy(); S[j]=v; C[j]=c2; new+=1; k=j; j=(j+dir_)%n if loop else j+dir_
        return new
    a1=spread(); a2=0
    V=(0,1,2) if t['kind'] in TURN or t['kind']==17 else (s0,)
    if t['sight']<3 or t['kind'] in TURN:
        for j in range(n):
            if M[j] is not None: continue
            b=(-1,None,0)
            for v in V:
                cc,w=P.find(F,j,v)
                if w is not None and cc>b[0] and okay(w[:2],P.m[v][:2]) and (cc<.93 or clear(F.face(j,w[:2]),P.face[v],p,v)): b=(cc,w,v)
            if b[0]>=.93: M[j]=b[1][:2].copy(); S[j]=b[2]; C[j]=b[0]; a2+=1
    a3=spread() if a2 else 0
    # two sights next to each other: the better one, without going to and fro
    lids=np.zeros(n); wr=np.zeros((n,2))
    for j in range(n):
        if M[j] is None: continue
        X,Y,w,h,o,c,a=P.eyes[S[j]]; g=cv2.GaussianBlur(F.face(j,M[j])[...,:3]@np.float32((.3,.55,.15)),(0,0),.8)[Y:Y+h,X:X+w]; k=a>.3
        cor=lambda u,v:float(np.corrcoef(u[k],v[k])[0,1]); wr[j]=cor(g,o),cor(g,c)
    return i,dict(new={j:(C[j],A3(M[j]),-1.) for j in range(n) if M[j] is not None and not good[j]},sight={j:int(S[j]) for j in range(n)},eyes=wr,n=n,known=int(good.sum()),parts=(a1,a2,a3))
if __name__=='__main__':
    T=Takes(); I=[int(v) for v in sys.argv[1:]] or [t['id'] for t in T.T if t['person']<6 and t['kind'] not in (16,18,19) and (t['sight']<3 or t['kind'] in TURN)]
    O={}; 
    with mp.Pool(2,maxtasksperchild=8) as P:
        for i,r in P.imap_unordered(work,sorted(I,key=lambda i:-T.T[i]['n'])):
            O[i]=r; t=T.T[i]; print(i,PEOPLE[t['person']],KIND.get(t['kind']),SIGHT[t['sight']],'n',r['n'],'known',r['known'],'new',len(r['new']),r['parts'],flush=True)
    pickle.dump(O,open('tracked_all.pkl' if len(sys.argv)<2 else 'tracked_try.pkl','wb')); print('known',sum(r['known'] for r in O.values()),'new',sum(len(r['new']) for r in O.values()),'of',sum(r['n'] for r in O.values()))
