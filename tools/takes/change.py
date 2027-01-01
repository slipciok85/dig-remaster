"""from walking to running and back: his arms go up and he leans forward while his feet go on. python3 change.py make [person_side ...] -> out/<person>_<side>.npz goR: at two moments of the cycle N drawings from the walk to the run, N back;
 in goR_deg the moment of the cycle of each, in degrees, and 360 more for each of the four parts. python3 change.py look out.jpg person_side ... : all of them
Both cycles go on meanwhile; in the middle lie the two drawings that are most alike, and not the moment where a foot comes down: there the walk has straight legs"""
import sys,os,numpy as np,cv2,time; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import mid,mend
from redo import load,view,OUT
from clean import marks,judge
AV='/home/claude/work/drawn/av1/'; N,HALF=8,.105; F=(.07,.15,.23,.31,.69,.77,.85,.93); # what lies in the very middle is torn: the arms go too far
P=[0,11,12,13,14,15,16,23,24,25,26,27,28,31,32]
def pair(n,half):
    "the drawing of the walk and that of the run"
    W=np.load(AV+n+'.walk.npz')['J'][:,P,:2]; R=np.load(AV+n+'.run.npz')['J'][:,P,:2]; best=None
    for i in range(60):
        a=i/60.
        if int(a*2)!=half or not .10<=(a*2)%1/2<=.42: continue
        for j in range(40):
            b=j/40.; far=((b-a+.5)%1)-.5
            if abs(far)>.12 or not .08<=((b*2)%1)/2<=.44: continue
            d=np.hypot(*(W[i]-R[j]).T); c=d.max()+1.5*d.mean()+160*abs(far)
            if best is None or c<best[0]: best=(c,i,j,float(d.max()),far)
    return best
def plan(n,down,half,D,shift=0):
    W,JW,R,JR=D; c,i,j,most,far=pair(n,half); L=[]
    for k in range(N):
        u=(k+1)/(N+1); f=F[k]; g=(u-.5)*2*HALF; a=(i/60.+g)%1; b=(j/40.+g)%1; s=1-f if down else f; x,y=int(round(a*60))%60,int(round(b*40))%40; e=a+far*s; L.append((W[x],R[y],s,JW[x]*(1-s)+JR[y]*s,(e%1)*360))
    return L,(i,j,most)
def draw(L,way):
    T=[mend.tight(a,b) for a,b,*_ in L]; y0,y1,x0,x1=min(t[0] for t in T),max(t[1] for t in T),min(t[2] for t in T),max(t[3] for t in T); m=way.endswith('m'); O=[]
    c=lambda q:(q[y0:y1,x0:x1][:,::-1].copy() if m else q[y0:y1,x0:x1])
    for r in mid.between([(c(a),c(b),f) for a,b,f,*_ in L],2,int(way[0])): o=np.zeros_like(L[0][0]); o[y0:y1,x0:x1]=r[:,::-1] if m else r; O.append(o)
    return O
def bad(O,L):
    "each beside the two that it was made from"
    r=[]
    for o,(a,b,f,*_) in zip(O,L):
        A,B,M=marks(a),marks(b),marks(o); r.append(max((A[1]*(1-f)+B[1]*f)*.94-M[1],0)/max(A[1],400)*6+max(min(A[0],B[0])-.01-M[0],0)*30+max(0,M[3]-max(A[3],B[3]))*2+max(0,(A[2]*(1-f)+B[2]*f)*.96-M[2])/A[2]*12)
    return np.array(r)
WAYS=('1','2','2m','4')
if __name__=='__main__' and sys.argv[1]=='make':
    for n in sys.argv[2:] or [p+'_'+s for p in ('low','brink','maggie') for s in ('side','slant','back','front','behind')]:
        t0=time.time(); W,JW,b=load(n+'.walk'); R,JR,_=load(n+'.run'); f=OUT+n+'.npz'; z=dict(np.load(f)); said=[]
        D,J,G=[],[],[]
        for half in (0,1):
            for down in (False,True):
                L,w=plan(n,down,half,(W,JW,R,JR)); S={q:draw(L,q) for q in WAYS}; V=np.stack([bad(S[q],L) for q in WAYS]); k=V.argmin(0)
                D+=[S[WAYS[k[i]]][i] for i in range(N)]; J+=[q[3] for q in L]; G+=[q[4]+360*(half*2+down) for q in L]; said.append('%d%s walk %d run %d most %.0f bad %s'%(half,' back' if down else '',*w,np.round(V.min(0),1).tolist()))
        z['goR_D']=np.stack(D); z['goR_J']=np.stack(J).astype(np.float32); z['goR_deg']=np.float32(G)
        np.savez_compressed(f+'.new.npz',**z); os.replace(f+'.new.npz',f); print(n,'%.0f s'%(time.time()-t0),' | '.join(said),flush=True)
if __name__=='__main__' and sys.argv[1]=='look':
    rows=[]; H=int(os.environ.get('H','200'))
    for n in sys.argv[3:]:
        z=np.load(OUT+n+'.npz')
        for t in ('goR',):
            D=z[t+'_D']; al=D[...,3].max(0)>60; ys,xs=np.nonzero(al); box=(max(0,ys.min()-4),ys.max()+5,max(0,xs.min()-4),xs.max()+5); C=[]
            for i,d in enumerate(D): g=view(d,box,H); cv2.putText(g,'%s %s %d'%(n,t,i) if not i else '%d'%i,(2,12),0,.4,(120,255,120),1); C.append(np.pad(g,((0,2),(0,2),(0,0))))
            rows.append(np.hstack(C))
    m=max(r.shape[1] for r in rows); s=np.vstack([np.pad(r,((0,0),(0,m-r.shape[1]),(0,0))) for r in rows]); cv2.imwrite(sys.argv[2],s,[1,88]); print(s.shape)
