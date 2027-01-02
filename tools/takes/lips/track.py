"""python3 track.py [take ids] : the face of somebody in every drawing where it is seen, also where it was not known so far -> tracked.npz
From a drawing whose face is known it is followed from one drawing to the next one (only a thirtieth of a second lies between them), from both sides of a gap."""
import sys; sys.path.insert(0,'/home/claude/work/lips')
from base import *
import os,pickle,json,multiprocessing as mp
import table
cv2.setNumThreads(1)
CR=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,60,1e-4)
ON={'idle','talk','talk2','walk','act'}
A3=lambda m:np.vstack([np.asarray(m,float),[0,0,1]])
def gray(f,bg=96.): return cv2.GaussianBlur((f[...,:3]@np.float32((.3,.55,.15)))+bg*(1-f[...,3]/255),(0,0),1.)
def line_of(person,sight):
    L=np.array(table.FACES[PEOPLE[person],SIGHT[sight]]['line'],float)-.5; return L
def mask_of(f,person,sight):
    "the face itself: from the brows to the chin, without the mouth"
    q=table.FACES[PEOPLE[person],SIGHT[sight]]; chin=np.array(q['chin'],float)-.5; L=line_of(person,sight); m=np.zeros((FH,FW),np.uint8); x0,x1=chin[:,0].min(),chin[:,0].max(); y1=chin[:,1].max()+1
    if sight==0: cv2.ellipse(m,(int(chin[:,0].mean()),58),(int((x1-x0)/2+4),int(y1-58)),0,0,360,255,-1); m[:26]=0
    else: cv2.rectangle(m,(int(x0-9),28),(int(x1+4),int(y1)),255,-1); P=np.int32([(x1+6,chin[-1,1]+1),(x1+6,y1+6),(chin[2,0]+12,y1+6)]); cv2.fillPoly(m,[P],0)
    m[int(L[:,1].min()-6):int(L[:,1].max()+9),int(L[0,0]-4):int(L[-1,0]+5)]=0; return m
class Film:
    def __init__(s,T,t):
        s.t=t; c,a=T.draw(t); s.c,s.a=c,a; s.h=t['J'][:,10]*(T.kx,T.ky)
    def face(s,i,m,K=1):
        t=s.t; d=s.cache(i); M=A3(m)@np.array([[1,0,t['x0']],[0,1,t['y0']],[0,0,1.]]); S=np.array([[K,0,(K-1)/2],[0,K,(K-1)/2],[0,0,1]],float); return cv2.warpAffine(d,(S@M)[:2].astype(np.float32),(FW*K,FH*K),flags=cv2.INTER_LINEAR)
    def cache(s,i):
        if getattr(s,'_i',None)!=i: s._i=i; a=s.a[i]; s._d=np.dstack([s.c[i].astype(np.float32)*(a[...,None]/255.),a.astype(np.float32)])
        return s._d
def step(F,i,mi,j,mask,guess=None):
    "the face of drawing j, from that of i"
    R=gray(F.face(i,mi)); d=F.h[j]-F.h[i]; best=(-1,None)
    for m0 in ([guess] if guess is not None else [])+[A3(mi)@np.array([[1,0,-d[0]],[0,1,-d[1]],[0,0,1.]]),A3(mi)]:
        G=gray(F.face(j,m0[:2])); W=np.eye(2,3,dtype=np.float32)
        try:
            cc,W=cv2.findTransformECC(R,G,W,cv2.MOTION_EUCLIDEAN,CR,mask,5); cc,W=cv2.findTransformECC(R,G,W,cv2.MOTION_AFFINE,CR,mask,5)
        except cv2.error: continue
        if cc>best[0]: best=(cc,np.linalg.inv(A3(W))@m0)
        if cc>.985: break
    return best
def okay(m,m0):
    "no face is as crooked as that"
    q=A3(m)@np.linalg.inv(A3(m0)); d=np.linalg.det(q[:2,:2]); u=np.linalg.svd(q[:2,:2])[1]; return .62<d<1.6 and u[0]/u[1]<1.55
def work(i):
    T=Takes(); t=T.T[i]; n=t['n']; s=t['sight']; p=t['person']; good=t['good'].astype(bool) if t['good'] is not None else np.zeros(n,bool)
    if not good.any(): return i,None
    F=Film(T,t); ref=T.find(p,0,s)[0]; stand=face_of(T,ref,0); mask=mask_of(stand,p,s); M=[t['face'][k].copy() if good[k] else None for k in range(n)]; CC=np.where(good,1.,0.); loop=t['kind'] in (0,1,15,2)
    base=np.median([t['face'][k] for k in np.nonzero(good)[0]],0)
    def run(a,dir_):
        "from a on, until the next one that is known"
        o={}; k=a; m=A3(M[a]); prev=None
        for _ in range(n):
            j=(k+dir_)%n if loop else k+dir_
            if not 0<=j<n or good[j]: return o,j if 0<=j<n else None,k,m
            cc,w=step(F,k,m[:2],j,mask,None if prev is None else prev@m)
            if w is None or cc<.90 or not okay(w[:2],base): return o,None,k,m
            prev=w@np.linalg.inv(m); prev=(prev+np.eye(3))/2; m=w; o[j]=(cc,m.copy()); k=j
        return o,None,k,m
    L=line_of(p,s); pts=np.c_[L[[0,1,2,3]],np.ones(4)].T
    def apart(a,b): # how far the mouth lies from one to the other, in pixels of the drawing
        return float(np.abs((np.linalg.inv(a)@pts-np.linalg.inv(b)@pts)[:2]).max())
    gaps=[k for k in np.nonzero(good)[0] if (k+1<n or loop) and not good[(k+1)%n]]; res={}; notes=[]
    for a in gaps:
        f,end,k,m=run(a,1); b=a
        while True: # the other end of the gap
            b=(b+1)%n if loop else b+1
            if b>=n or good[b]: break
        g={}
        if b<n: g,_,_,_=run(b,-1)
        full=(b-a-1)%n if loop else b-a-1; w=None
        if b<n and end==b: # did it arrive where the other one is?
            cc,q=step(F,k,m[:2],b,mask); w=apart(q,A3(M[b])) if q is not None else 99
        J=sorted(set(f)|set(g),key=lambda j:(j-a)%n)
        for j in J:
            x=(j-a)%n; y=(b-j)%n if b<n else 999
            if j in f and j in g:
                d=apart(f[j][1],g[j][1]); u=y/(x+y)
                if d<6: q=f[j][1]*u+g[j][1]*(1-u); c=min(f[j][0],g[j][0])
                else: q,c=(f[j][1],f[j][0]) if x<=y else (g[j][1],g[j][0]); c-=.001*d
                res[j]=(c,q,d)
            else: q=f.get(j) or g[j]; res[j]=(q[0],q[1],-1.)
        notes.append((a,b,full,len(f),len(g),None if w is None else round(w,1)))
    if not good[0] and not loop: # before the first one
        a=int(np.nonzero(good)[0][0]); g,_,_,_=run(a,-1); res.update({j:(c,q,-1.) for j,(c,q) in g.items()}); notes.append((-1,a,a,0,len(g),None))
    return i,dict(new=res,notes=notes,n=n,known=int(good.sum()))
if __name__=='__main__':
    T=Takes(); I=[int(v) for v in sys.argv[1:]] or [t['id'] for t in T.T if t['good'] is not None and t['person']<6 and t['kind'] in (0,1,2,15,17) and t['good'].any() and not t['good'].all()]
    O={}
    with mp.Pool(min(8,os.cpu_count())) as P:
        for i,r in P.imap_unordered(work,sorted(I,key=lambda i:-T.T[i]['n'])):
            if r is None: continue
            O[i]=r; t=T.T[i]; print(i,PEOPLE[t['person']],KIND.get(t['kind']),SIGHT[t['sight']],'n',r['n'],'known',r['known'],'new',len(r['new']),r['notes'][:6],flush=True)
    pickle.dump(O,open('/home/claude/work/lips/tracked%s.pkl'%('' if len(sys.argv)<2 else '_part'),'wb'))
    print('known',sum(r['known'] for r in O.values()),'new',sum(len(r['new']) for r in O.values()),'of',sum(r['n'] for r in O.values()))
