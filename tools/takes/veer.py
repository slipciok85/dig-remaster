"""he walks or runs round a bend: what lies between two of the five sights, at the same moment of the step. python3 veer.py make [low_slant.veW ...] -> veer/<person>_<sight>.veW|veR.npz, encoded as av1/...
<sight> and the one after it (front slant side back behind); for every second drawing of the cycle one a third of the way and one two thirds. python3 veer.py look out.jpg low_slant.veW ...: all of them"""
import sys,os,numpy as np,cv2,time; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import mid,mend,pack,bridges
from redo import load,view
from clean import marks
from change import bad
V='/home/claude/work/drawn/veer/'; SIGHT=pack.SIGHT; WAYS=(('1','2','4') if os.environ.get('SLOW') else ('2','4')); F=(1/3.,2/3.)
def both(p,s,kind):
    t={'veW':'walk','veR':'run'}[kind]; q=[load('%s_%s.%s'%(p,SIGHT[i],t)) for i in (s,s+1)]
    if s==2: # half from behind he was drawn looking to the other side: in a mirror, and there the other foot is in front
        D,J,b=q[1]; n=len(D); I=(np.arange(n)+n//2)%n; J=J[I].copy(); J[...,0]*=-1; J=np.stack([bridges.swap(j) for j in J]); q[1]=(D[I][:,:,::-1],J,[-(b[0]+D.shape[2]),b[1]])
    B=[tuple(int(v) for v in r[2][:2]) for r in q]; x0,y0=min(b[0] for b in B),min(b[1] for b in B)
    x1,y1=max(b[0]+r[0].shape[2] for b,r in zip(B,q)),max(b[1]+r[0].shape[1] for b,r in zip(B,q)); O=[]
    for (D,J,_),b in zip(q,B): o=np.zeros((len(D),y1-y0,x1-x0,4),np.uint8); o[:,b[1]-y0:b[1]-y0+D.shape[1],b[0]-x0:b[0]-x0+D.shape[2]]=D; O.append((o,J))
    return O,np.int32((x0,y0,x1,y1))
def make(name):
    t0=time.time(); n,kind=name.split('.'); p,s=n.split('_'); s=SIGHT.index(s); ((A,JA),(B,JB)),b=both(p,s,kind); N=len(A); L=[]
    for i in range(0,N,2):
        for f in F: L.append((A[i],B[i],f,JA[i]*(1-f)+JB[i]*f,i*360./N))
    S={}
    for w in WAYS:
        o=[]
        for k in range(0,len(L),2):
            G=L[k:k+2]; y0,y1,x0,x1=mend.tight(G[0][0],G[0][1]); c=lambda q:q[y0:y1,x0:x1]
            for r in mid.between([(c(a),c(e),f) for a,e,f,*_ in G],2,int(w)): z=np.zeros_like(A[0]); z[y0:y1,x0:x1]=r; o.append(z)
        S[w]=o
    Q=np.stack([bad(S[w],L) for w in WAYS]); k=Q.argmin(0); D=np.stack([S[WAYS[k[i]]][i] for i in range(len(L))]); np.savez_compressed(V+name+'.npz',D=D,J=np.stack([q[3] for q in L]).astype(np.float32),deg=np.float32([q[4] for q in L]),box=b,bad=Q.min(0)); print(name,len(D),'worst',np.round(np.sort(Q.min(0))[-5:],1).tolist(),'%.0f s'%(time.time()-t0),flush=True)
def encode(name):
    n,kind=name.split('.'); z=np.load(V+name+'.npz'); pack.takes=lambda _:([(kind,z['D'],z['J'],0.,z['deg'])],z['box']); pack.encode(n)
ALL=['%s_%s.%s'%(p,s,k) for k in ('veW','veR') for p in ('low','maggie','brink') for s in SIGHT[:4]]
def limbs(name):
    "drawings in which a foot or a hand that both others have is missing"
    n,kind=name.split('.'); p,s=n.split('_'); s=SIGHT.index(s); ((A,JA),(B,JB)),b=both(p,s,kind); z=np.load(V+name+'.npz'); D=z['D']; N=len(A); out=[]
    def on(q,j):
        x,y=int(round(j[0]*1.10-b[0])),int(round(j[1]*1.15-b[1])); v=q[max(0,y-9):y+10,max(0,x-9):x+10,3]; return float((v>150).mean()) if v.size else 0.
    for k in range(len(D)):
        i=k//2*2; f=F[k%2]; w=0.
        for g in ((27,29,31),(28,30,32),(25,),(26,),(15,),(16,)):
            u=[np.mean([on(q,J[j]) for j in g]) for q,J in ((A[i],JA[i]),(B[i],JB[i]),(D[k],z['J'][k]))]
            if min(u[0],u[1])>.45: w=max(w,min(u[0],u[1])-u[2])
        out.append(w)
    return np.array(out)
def better(name,most=.45):
    "what came out torn: other ways to draw it; where none is whole, that of the step just before or after, or one of the two sides themselves"
    n,kind=name.split('.'); p,s=n.split('_'); s=SIGHT.index(s); ((A,JA),(B,JB)),b=both(p,s,kind); z=dict(np.load(V+name+'.npz')); D,q=z['D'].copy(),z['bad'].copy(); most=most if kind=='veR' else 1.; n0=int((q>most).sum()); N=len(A); m=len(D)//2; said=[]
    for k in np.nonzero(q>most)[0]:
        i=k//2*2; f=F[k%2]; y0,y1,x0,x1=mend.tight(A[i],B[i]); L=[(A[i],B[i],f)]
        for w in ('1','1m','2m','4m'):
            g=w.endswith('m'); c=lambda r:(r[y0:y1,x0:x1][:,::-1].copy() if g else r[y0:y1,x0:x1]); r=list(mid.between([(c(A[i]),c(B[i]),f)],2,int(w[0])))[0]; o=np.zeros_like(A[0]); o[y0:y1,x0:x1]=r[:,::-1] if g else r; v=float(bad([o],L)[0])
            if v<q[k]: q[k]=v; D[k]=o
    good=D.copy(); ok=q<=most
    for k in np.nonzero(~ok)[0]:
        for d in (1,-1,2,-2):
            t=(k//2+d)%m*2+k%2
            if ok[t]: D[k]=good[t]; z['J'][k]=z['J'][t]; said.append(d); break
        else: i=k//2*2; D[k]=(A if k%2==0 else B)[i]; z['J'][k]=(JA if k%2==0 else JB)[i]; said.append(0)
    z['D']=D; np.savez_compressed(V+name+'.npz',**z); print(name,n0,'were torn, taken from beside',len([v for v in said if v]),'nothing between',said.count(0),flush=True)
if __name__=='__main__' and sys.argv[1]=='make':
    for n in sys.argv[2:] or ALL: make(n); encode(n)
if __name__=='__main__' and sys.argv[1]=='look':
    rows=[]; H=int(os.environ.get('H','150'))
    for n in sys.argv[3:]:
        z=np.load(V+n+'.npz'); D=z['D']; al=D[...,3].max(0)>60; ys,xs=np.nonzero(al); box=(max(0,ys.min()-4),ys.max()+5,max(0,xs.min()-4),xs.max()+5); C=[]
        for i,d in enumerate(D): g=view(d,box,H); cv2.putText(g,'%s %d'%(n,i) if not i else '%d'%i,(2,12),0,.4,(120,255,120),1); C.append(np.pad(g,((0,2),(0,2),(0,0))))
        c=int(os.environ.get('COLS','20')); C+=[np.zeros_like(C[0])]*(-len(C)%c); rows+=[np.hstack(C[r:r+c]) for r in range(0,len(C),c)]
    m=max(r.shape[1] for r in rows); s=np.vstack([np.pad(r,((0,0),(0,m-r.shape[1]),(0,0))) for r in rows]); cv2.imwrite(sys.argv[2],s,[1,88]); print(s.shape)
if __name__=='__main__' and sys.argv[1]=='better':
    for n in sys.argv[2:] or ALL: better(n); encode(n)
