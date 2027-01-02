"""python3 parts.py [take ids] : the mouth, the far (left) eye and the near (right) one of everybody are looked for in every drawing by themselves, each with its own way to the face, from
the side from which it looks most alike, and only where nothing lies in front of it -> parts.pkl"""
import sys; sys.path.insert(0,'/home/claude/work/lips')
from follow import *
from eyes import BOX
import lips
from scipy import ndimage as nd
TR=lambda x,y:np.array([[1,0,x],[0,1,y],[0,0,1.]])
def ROT(deg,cx,cy): c,s=np.cos(np.radians(deg)),np.sin(np.radians(deg)); return TR(cx,cy)@np.array([[c,-s,0],[s,c,0],[0,0,1.]])@TR(-cx,-cy)
def box_of(p,v,b):
    "where a part lies in the face: x0,y0,x1,y1"
    if b==0: L=line_of(p,v); return int(L[0,0]-(8 if v==2 else 6)),int(L[:,1].min()-12),int(L[-1,0]+8),int(L[:,1].max()+9)
    B=BOX[PEOPLE[p],SIGHT[v]]; B=sorted(B,key=lambda q:q[0]); B=[None]*(2-len(B))+B; q=B[b-1]
    return None if q is None else (int(q[0]-1),int(q[1]-1),int(q[2]+2),int(q[3]+1))
class Refs:
    "what the parts look like: as the person was drawn standing there, and with the new mouths and eyes"
    def __init__(s,T,p):
        s.P=Stand(T,p); s.tpl={}; s.box={}; s.mid={}
        for v in range(3):
            r=s.P.ref[v]; c,a=T.draw(r,0,1); m=r['face'][0]; D=A3(m)@TR(r['x0'],r['y0']); W=lambda d:np.ascontiguousarray(cv2.warpAffine(d.astype(np.float32),D[:2].astype(np.float32),(FW,FH),flags=cv2.INTER_LINEAR))
            look=lambda k,l:gray(W(lips.paint(c[0],a[0],r['x0'],r['y0'],p,v,m,k,lids=l)))
            own=s.P.gray[v]; M_=[own]+[look(k,0) for k in range(5)]; E_=[own]+[look(0,l) for l in range(3)]
            for b in range(3):
                q=box_of(p,v,b); s.box[v,b]=q
                if q is None: continue
                s.mid[v,b]=((q[0]+q[2])/2,(q[1]+q[3])/2); s.tpl[v,b]=[np.ascontiguousarray(g[q[1]:q[3],q[0]:q[2]].astype(np.float32)) for g in (M_ if b==0 else E_)]
def ncc(a,b): a=a-a.mean(); b=b-b.mean(); return float((a*b).sum()/(np.sqrt((a*a).sum()*(b*b).sum())+1e-6))
class Look:
    def __init__(s,F): s.F=F; s.g=[None]*len(F.q)
    def gray(s,j):
        if s.g[j] is None: d,x,y=s.F.q[j]; d=d.astype(np.float32); s.g[j]=(cv2.copyMakeBorder((d[...,:3]@np.float32((.3,.55,.15)))*(d[...,3]/255)+96*(1-d[...,3]/255),30,30,30,30,cv2.BORDER_CONSTANT,value=96),x-30,y-30)
        return s.g[j]
    def part(s,j,A,q,more):
        g,x,y=s.gray(j); M=TR(-q[0]+more,-q[1]+more)@A@TR(x,y); return cv2.GaussianBlur(cv2.warpAffine(g,M[:2].astype(np.float32),(q[2]-q[0]+2*more,q[3]-q[1]+2*more),borderMode=cv2.BORDER_REPLICATE),(0,0),1.)
    def find(s,j,A,R,v,b,rad=8,angles=(0,-6,6,-12,12),wide=(1.,)):
        "the best place near A: how alike it is (0..1), the way to the face, which of the pictures it was"
        q=R.box[v,b]; best=(-1,None,0,0)
        for sx in wide:
          for deg in angles:
            B=ROT(deg,*R.mid[v,b])@TR(*R.mid[v,b])@np.diag([1/sx,1,1])@TR(-R.mid[v,b][0],-R.mid[v,b][1])@A; w=s.part(j,B,q,rad)
            for n,t in enumerate(R.tpl[v,b]):
                r=cv2.matchTemplate(w,t,cv2.TM_CCOEFF_NORMED); _,top,_,at=cv2.minMaxLoc(r); top-=abs(deg)*.002+.06*abs(sx-1)+.012*max(0,np.hypot(at[0]-rad,at[1]-rad)-4)
                if top>best[0]: best=(top,TR(rad-at[0],rad-at[1])@B,n,deg)
        if best[1] is None or best[0]<.3: return None
        B=best[1]; t=R.tpl[v,b][best[2]]
        for kind in (cv2.MOTION_EUCLIDEAN,cv2.MOTION_AFFINE):
            w=s.part(j,B,q,3); M=np.float32([[1,0,3],[0,1,3]])
            try:
                _,M=cv2.findTransformECC(t,w,M,kind,(3,40,1e-4),None,1); C=TR(q[0]-3,q[1]-3)@TR(3,3)@np.linalg.inv(np.vstack([M,[0,0,1]]))@TR(-q[0]+3,-q[1]+3) # the window begins 3 before the box
                l=C[:2,:2]; u=np.linalg.svd(l)[1]; far=np.hypot(*(C@[*R.mid[v,b],1]-[*R.mid[v,b],1])[:2])
                if far<3 and u[1]>.92 and u[0]<1.09 and (kind==cv2.MOTION_EUCLIDEAN or ncc(s.part(j,C@B,q,0),t)>ncc(s.part(j,B,q,0),t)+.004): B=C@B
            except cv2.error: pass
        S=[ncc(s.part(j,B,q,0),t) for t in R.tpl[v,b]]; n=int(np.argmax(S)); return S[n],B,n,S
def work(i):
    T=Takes(); t=T.T[i]; n=t['n']; p=t['person']; s0=min(t['sight'],2); W=ALL.get(i,{}); good=t['good'].astype(bool) if t['good'] is not None else np.zeros(n,bool); new=W.get('new',{}); G=[A3(t['face'][k]) if good[k] else A3(np.asarray(new[k][1])[:2]) if k in new else None for k in range(n)]; S0=[W.get('sight',{}).get(k,s0) for k in range(n)]
    have=[k for k in range(n) if G[k] is not None]
    if not have: return i,None
    F=Film(T,t); K=Look(F); R=Refs(T,p); loop=t['kind'] in (0,1,15,2,3) or (int(t['at'])&8 and t['kind']==17); near=lambda j:min(have,key=lambda k:min(abs(k-j),n-abs(k-j)) if loop else abs(k-j)); OUT={}
    for b in range(3):
        C=[]; last=None
        for j in range(n):
            k=near(j); d=F.h[j]-F.h[k]; A=G[k]@TR(-d[0],-d[1]); v=S0[k]; c=[]; rad=6 if k==j else 9
            order=[v] if t['kind'] not in TURN else [v]+[u for u in ((1,) if v==0 else (0,2) if v==1 else (1,))]
            for u in order:
                if R.box[u,b] is None: continue
                if u!=v:
                    if c and c[0][1]>.93: break
                    if R.box[v,b] is None: a_=R.mid[v,2 if b else 0]; 
                    else: a_=R.mid[v,b]
                    z=R.mid[u,b]; B=TR(z[0]-a_[0],z[1]-a_[1])@A
                else: B=A
                f=K.find(j,B,R,u,b,rad+(0 if u==v else 2))
                if f is None and last and last[0]==u: f=K.find(j,last[1],R,u,b,4,(0,))
                if f and okay(f[1][:2],R.P.m[u][:2]): c.append((u,f[0],f[1],f[2],f[3]))
            if c: q=max(c,key=lambda q:q[1]-(0 if q[0]==v else .03)); last=(q[0],q[2])
            C.append(c)
        OUT[b]=C
    return i,dict(n=n,cand=OUT,loop=bool(loop),sight=S0,given=[g is not None for g in G],head=F.h)
ALL=pickle.load(open('/home/claude/work/lips/tracked_all.pkl','rb')) if os.path.exists('/home/claude/work/lips/tracked_all.pkl') else {}
if __name__=='__main__':
    T=Takes(); I=[int(v) for v in sys.argv[1:]] or [t['id'] for t in T.T if t['person']<6 and t['kind'] not in (16,18,19) and (t['good'] is not None and t['good'].any() or ALL.get(t['id'],{}).get('new'))]
    O={}
    with mp.Pool(2,maxtasksperchild=6) as Q:
        for i,r in Q.imap_unordered(work,sorted(I,key=lambda i:-T.T[i]['n'])):
            if r is None: continue
            O[i]=r; t=T.T[i]; f=lambda b:[max([q[1] for q in c],default=0) for c in r['cand'][b]]; print(i,PEOPLE[t['person']],KIND.get(t['kind']),SIGHT[t['sight']],'n',r['n'],'mouth %.2f far %.2f near %.2f'%tuple(np.median(f(b)) for b in range(3)),flush=True)
    pickle.dump(O,open('parts.pkl' if len(sys.argv)<2 else 'parts_try.pkl','wb')); print(len(O),'films')
