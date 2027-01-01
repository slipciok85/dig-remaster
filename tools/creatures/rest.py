"""pictures of costumes 183, 184 and 218 that nobody had painted: the body of the painting whose picture is most like it, the tail as the game bends it: python3 rest.py [sheet.jpg] -> rest.pkl"""
import sys; sys.path[:0]=["/home/claude/work/rodent","/home/claude/work/beasts"]; MY=sys.argv[1:]; sys.argv=['x','202']
import numpy as np,cv2,pickle,struct,zlib,heapq
from scipy.interpolate import splprep,splev
import bpose,beastdata as data
from dump import safe
from dump import key32
from cos import palettes
d,cls,A,POSES,plain=bpose.read(); B=data.Beasts(); K={(p['c'],p['key']):p for p in POSES}; R=safe('/home/claude/work/rodent/rm_full'); G=5; M=6
TODO=[(c,i) for c in (183,184,218) for i,l in enumerate(R[c]) if (c,key32(c,l[3],l[4],l[1],l[2])) not in K]
def painting(c,l,m=M):
    "the painting over the frame of its picture, with m pixels more on each side: premultiplied"
    p=K[c,key32(c,l[3],l[4],l[1],l[2])]; h,w=l[4].shape; o=np.zeros(((h+2*m)*G,(w+2*m)*G,4),np.float32); g=p['fine'] or 8
    for a,ax,ay,s,fl,cut in p['parts']:
        q=B.art(a).astype(np.float32); q=q[:,::-1] if fl else q
        if abs(s*G/g-1)>.001: q=cv2.resize(q,None,fx=s*G/g,fy=s*G/g,interpolation=cv2.INTER_AREA)
        u,v=int(round((ax-l[1]+m)*G)),int(round((ay-l[2]+m)*G)); u0,v0=max(0,u),max(0,v); q=q[v0-v:,u0-u:]; t=o[v0:v0+q.shape[0],u0:u0+q.shape[1]]; q=q[:t.shape[0],:t.shape[1]]; t[:]=q+t*(1-q[...,3:]/255.)
    return o
def parts(on):
    "body, and the longest thin thing that hangs on it"
    core=cv2.morphologyEx(np.pad(on,3).astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))[3:-3,3:-3]>0; thin=on&~core; n,l,st,_=cv2.connectedComponentsWithStats(thin.astype(np.uint8),connectivity=8); best=None
    for k in range(1,n):
        q=l==k; P=np.argwhere(q)[:,::-1]; C=np.argwhere(core)[:,::-1]; e=max(np.hypot(*(C-p).T).min() for p in P) if len(C) else 0
        if best is None or e>best[0]: best=(e,q)
    return core,(best[1] if best and best[0]>4 else np.zeros_like(on))
SRC=[(c,i,fl,l) for c in (180,183,184) for i,l in enumerate(R[c]) if (c,i) not in TODO and l[4].shape[1]<70 for fl in (0,1)]
def turn(l,fl): return l if not fl else (l[0],1-l[1]-l[4].shape[1],l[2],l[3][:,::-1],l[4][:,::-1])
FORCE={(183,3):(183,8,0),(183,4):(183,193,0),(183,5):(183,193,0),(183,47):(183,96,0),(183,97):(183,96,0),(183,94):(183,102,0),(184,3):(183,101,0),(184,13):(183,101,0)}
def best(l,only=None):
    on=l[4]; core,tail=parts(on); b=on&~tail; T=np.pad(b.astype(np.float32),30); L=np.pad(LUM[l[3]]*b,30); out=[]
    for c,i,fl,q in SRC:
        if only and (c,i,fl)!=only: continue
        q=turn(q,fl); c2,t2=parts(q[4]); b2=(q[4]&~t2).astype(np.float32)
        if b2.shape[0]>T.shape[0] or b2.shape[1]>T.shape[1]: continue
        m=cv2.matchTemplate(T,b2,cv2.TM_CCORR); _,v,_,(x,y)=cv2.minMaxLoc(m); u=b.sum()+b2.sum()-v; w=L[y:y+b2.shape[0],x:x+b2.shape[1]]; both=(w>0)&(b2>0); df=np.abs(w-LUM[q[3]]*b2)[both].mean()/90 if both.any() else 1; out.append((v/u-.35*df,c,i,fl,x-30,y-30))
    out.sort(reverse=True); return out[:3],core,tail
LUM=palettes(20)[-1].astype(np.float32)@np.float32((.3,.55,.15)); LUM=palettes(19)[-1].astype(np.float32)@np.float32((.3,.55,.15))
def tail(o,on,t,core,m=M):
    P=np.argwhere(t)[:,::-1]+.5; C=np.argwhere(core)[:,::-1]+.5; d_=np.array([np.hypot(*(C-p).T).min() for p in P]); a=tuple(P[d_.argmin()]); S=[tuple(q) for q in P]; D={a:0.}; pre={}; Q=[(0.,a)]
    while Q:
        e,q=heapq.heappop(Q)
        if e>D[q]: continue
        for r in S:
            s=np.hypot(r[0]-q[0],r[1]-q[1])
            if 0<s<3.2 and e+s**1.6<D.get(r,1e9): D[r]=e+s**1.6; pre[r]=q; heapq.heappush(Q,(D[r],r))
    e=max(D,key=lambda q:D[q]); L=[e]
    while L[-1] in pre: L.append(pre[L[-1]])
    L=L[::-1]; c=C[np.hypot(*(C-np.float64(a)).T).argmin()]; mid=C.mean(0); L=[tuple(c+(mid-c)/max(1,np.hypot(*(mid-c)))*1.2)]+L; P=np.float32(L)
    if len(P)<4: return o
    tck,_=splprep(P.T,s=len(P)*.16,k=3); x,y=map(np.array,splev(np.linspace(0,1,400),tck)); x,y=(x+m)*G,(y+m)*G; seg=np.r_[0,np.cumsum(np.hypot(np.diff(x),np.diff(y)))]/G; whole=seg[-1]; H,W=o.shape[:2]; S=3; im=np.zeros((H*S,W*S,4),np.float32); r=lambda f:(1.15*(1-f)**.8+.26)*G*.5
    for lay in (0,1,2):
        for i in range(0,400,2):
            f=seg[i]/max(whole,.1); q=r(f); ring=.5+.5*np.cos(seg[i]*2*np.pi/.85); col=np.float32((24,20,34)) if lay==0 else np.float32((52,58,92))*(1-.34*ring)+np.float32((122,134,170))*.34*ring if lay==1 else np.float32((134,146,184)); rad=q+.13*G if lay==0 else q if lay==1 else q*.32
            if lay==2 and ring<.4: continue
            cv2.circle(im,(int(round(x[i]*S*16)),int(round((y[i]-(q*.38 if lay==2 else 0))*S*16))),int(round(rad*S*16)),(*[float(v) for v in col],255.),-1,cv2.LINE_AA,4)
    im=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA); return o+im*(1-o[...,3:]/255.)
def one(c,i):
    l=R[c][i]; on=l[4]
    for a,b in [(c,j) for j in range(len(R[c]))]: # the same picture in another place
        q=R[a][b]
        for fl in (0,1):
            t=turn(q,fl)
            if (a,b) not in TODO and t[4].shape==on.shape and (t[4]==on).all() and (np.where(on,t[3],0)==np.where(on,l[3],0)).all(): o=painting(a,q); return (o[:,::-1] if fl else o),'same as %d.%d'%(a,b)
    if on.shape[1]>70: # the net comes down: of each spot the painting whose picture is most like it there
        h,w=on.shape; m=M; P=palettes(19)[-1].astype(np.float32); full=lambda q:np.pad(np.dstack([P[q[3]]*q[4][...,None],q[4]*255.]),((m,m),(m,m),(0,0))).astype(np.float32); T=full(l); S=[]
        for j,sh in ((126,range(-14,15,2)),(127,range(-14,15,4)),(124,(0,)),(192,(0,)),(123,(0,))):
            q=R[c][j]; a,b=full(q),(O_.get((c,124)) if j==124 else painting(c,q))
            if b is None: continue
            for dx in (sh if j!=126 else range(-14,15,2)):
                for dy in (range(-14,7,2) if j in (126,127) else (0,)):
                    X=(q[1]-l[1]) if j not in (126,127) else (w-q[4].shape[1]); X=int(X)+dx; Y=(q[2]-l[2] if j not in (126,127) else h-q[4].shape[0])+dy; r=np.zeros_like(T); z=np.zeros((T.shape[0]*G,T.shape[1]*G,4),np.float32); a0,b0=max(0,X),max(0,Y); a1,b1=min(T.shape[1],X+a.shape[1]),min(T.shape[0],Y+a.shape[0])
                    if a1<=a0 or b1<=b0: continue
                    r[b0:b1,a0:a1]=a[b0-Y:b1-Y,a0-X:a1-X]; z[b0*G:b1*G,a0*G:a1*G]=b[(b0-Y)*G:(b1-Y)*G,(a0-X)*G:(a1-X)*G]; S.append((r,z))
        C=[]
        for r,z in S: e=np.abs(r[...,:3]-T[...,:3]).sum(-1)/3*((r[...,3]>0)&(T[...,3]>0)); e=np.where((r[...,3]>0)!=(T[...,3]>0),120.,e); C.append(cv2.GaussianBlur(e.astype(np.float32),(0,0),1.6))
        k=np.stack(C).argmin(0); use=np.unique(k); W_=np.stack([cv2.GaussianBlur(np.kron((k==u).astype(np.float32),np.ones((G,G),np.float32)),(0,0),G*.45) for u in use]); W_/=W_.sum(0,keepdims=True)+1e-6; o=sum(W_[n][...,None]*S[u][1] for n,u in enumerate(use)); near=cv2.GaussianBlur(np.kron(cv2.dilate((T[...,3]>0).astype(np.uint8),np.ones((3,3),np.uint8)),np.ones((G,G),np.uint8)).astype(np.float32),(0,0),1.5); return o*near[...,None],'net of %d'%len(use)
    L,core,t=best(l,FORCE.get((c,i))); v,a,b,fl,x,y=L[0]; q=turn(R[a][b],fl); o=painting(a,R[a][b]); o=o[:,::-1] if fl else o; c2,t2=parts(q[4]); off=np.kron(cv2.dilate(np.pad(t2,M).astype(np.uint8),np.ones((3,3),np.uint8)),np.ones((G,G),np.uint8)).astype(np.float32); keep=np.kron(np.pad(cv2.dilate((q[4]&~t2).astype(np.uint8),np.ones((3,3),np.uint8)),M),np.ones((G,G),np.uint8)); near=np.kron(np.pad((q[4]&~t2).astype(np.uint8),M),np.ones((G,G),np.uint8)); off=off*(1-near); o=o*(1-cv2.GaussianBlur(off,(0,0),1.2))[...,None]
    # the paint of the tail inside the body stays, what lies outside of it goes
    h,w=on.shape; Q=np.zeros(((h+2*M)*G,(w+2*M)*G,4),np.float32); S_=np.float32([[1,0,x*G],[0,1,y*G]]); Q=cv2.warpAffine(o,S_,(Q.shape[1],Q.shape[0]))
    if t.any(): Q=tail(Q,on,t,core)
    return Q,'%.2f %d.%d%s'%(v,a,b,'f' if fl else '')
O_={}
if __name__=='__main__':
    O=O_; T=[]
    for c,i in TODO:
        o,t=one(c,i); print(c,i,t); 
        if o is None: continue
        O[c,i]=o; l=R[c][i]; P=palettes(19)[-1].astype(np.uint8); g=np.where(l[4][...,None],P[l[3]],np.uint8((90,60,92))); g=np.pad(g,((M,M),(M,M),(0,0))); g[:M]=g[-M:]=(90,60,92); g[:,:M]=g[:,-M:]=(90,60,92); g=cv2.resize(g,None,fx=G,fy=G,interpolation=cv2.INTER_NEAREST); r=(o[...,:3]+np.float32((90,60,92))*(1-o[...,3:]/255.)).clip(0,255).astype(np.uint8); z=np.vstack([g[15:-15],r[15:-15]])[...,::-1].copy(); cv2.putText(z,'%d.%d %s'%(c,i,t),(1,10),0,.33,(0,255,255),1); T.append(z)
    rows=[]; r=[]; w=0
    for t in T+[None]:
        if r and (t is None or w+t.shape[1]>1800):
            H=max(q.shape[0] for q in r); z=np.hstack([np.pad(q,((0,H-q.shape[0]+4),(0,4),(0,0))) for q in r]); rows.append(np.pad(z,((0,0),(0,max(0,1900-z.shape[1])),(0,0)))[:,:1900]); r=[]; w=0
        if t is not None: r.append(t); w+=t.shape[1]+4
    cv2.imwrite(MY[0] if MY else '/tmp/rest.jpg',np.vstack(rows),[1,88]); pickle.dump(O,open('/home/claude/work/rodent/rest.o.pkl','wb'))
    arts=[]; poses=[]; seen={}
    for (c,i),o in sorted(O.items()):
        an,x,y,px,on=R[c][i]; q=o.clip(0,255).round().astype(np.uint8); ys,xs=np.nonzero(q[...,3]>2); a0,b0,a1,b1=xs.min(),ys.min(),xs.max()+1,ys.max()+1; q=q[b0:b1,a0:a1]; k=q.tobytes()
        if k not in seen: z=zlib.compress(np.diff(q.transpose(2,0,1),axis=2,prepend=0).astype(np.uint8).tobytes(),9); seen[k]=len(arts); arts.append(struct.pack('<4I',q.shape[1],q.shape[0],1,len(z))+z)
        ax,ay=x-M+a0/G,y-M+b0/G
        for fl in (0,1):
            t=turn(R[c][i],fl); poses.append((c,on.shape[1],on.shape[0],t[1],y,G,[(seen[k],1-ax-q.shape[1]/G if fl else ax,ay,fl)],key32(c,t[3],t[4],t[1],y)))
    pickle.dump(dict(arts=arts,poses=poses,plain={}),open('/home/claude/work/rodent/rest.pkl','wb')); print(len(arts),'paintings %.2f MB'%(sum(map(len,arts))/1e6),len(poses),'pictures')
