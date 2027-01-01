"""a run as even as a walk: its film holds four or five times the same two steps, eight drawings each, and never at the same moments. Put in one row by the moment of the step that each one shows they make one cycle with four times as many.
python3 gather.py sheet out.jpg low_side ...  |  python3 gather.py build low_side ... -> run_D, run_J of out/<name>.npz"""
import sys; sys.path.insert(0,'/home/claude/work/drawn')
import os; os.environ.setdefault('DATA','/home/claude/work/v214/DigRemaster-linux/data/')
from loops import *
from runs import RUN,EARLY
USE=[11,12,13,14,15,16,23,24,25,26,27,28,29,30,31,32] # shoulders to toes
FROM={('maggie','side'):78} # what is before that does not go on evenly: she takes one step too many
BAD={('low','side'):(26,27),('brink','side'):(26,37,50),('maggie','side'):(50,)} # (person, sight) -> drawings of the film that are torn or smeared
def curve(ph,X,n=3,w=None):
    "a closed line through all of them"
    A=np.concatenate([np.ones((len(ph),1))]+[np.stack([np.cos(2*np.pi*k*ph),np.sin(2*np.pi*k*ph)],1) for k in range(1,n+1)],1); K=np.linalg.lstsq(A.T@A+np.eye(A.shape[1])*.02,A.T@X,rcond=None)[0]
    return lambda q:np.concatenate([np.ones((len(q),1))]+[np.stack([np.cos(2*np.pi*k*q),np.sin(2*np.pi*k*q)],1) for k in range(1,n+1)],1)@K
def moved(q,x,y): return q if abs(x)+abs(y)<.3 else cv2.warpAffine(q,np.float32([[1,0,x],[0,1,y]]),(q.shape[1],q.shape[0]),flags=cv2.INTER_LINEAR)
def gathered(p,s,first='L',early=None):
    "-> film, [(moment of the cycle, which cycle, drawing, time)], how far he is from where he should be then"
    early=max(early or 0,FROM.get((p,s),0)) or None; c=clip(RUN[s],p,s); E=[e for e in beats(c) if e[0]>=(early or 20)]; L=[e[0] for e in E if e[1]==first]; R=[]
    J=np.asarray(c.J,float)[:,USE,:2]; T=np.asarray(c.t,float); whole=np.arange(len(J)); at=lambda t:np.array([[np.interp(t,whole,J[:,a,b]) for b in range(2)] for a in range(len(USE))])
    # every foot that comes down counts, whichever it is said to be: one is taken for the other now and then
    A=np.array([e[0] for e in E]); h=np.median(np.diff(A)); k=np.round((A-A[0])/h)
    for _ in range(3): h,a0=np.polyfit(k,A,1); k=np.round((A-a0)/h)
    odd=sum((1 if (int(q)%2==1)==(e[1]==first) else -1) for q,e in zip(k,E)); P=2*h; t0=a0+h*(1 if odd>0 else 0); I=[i for i,t in enumerate(T) if (early or A[0]-P*.4)<=t<=T[-1] and i not in BAD.get((p,s),())]
    X=np.array([at(T[i]) for i in I]); hip=X[:,[6,7]].mean(1,keepdims=True); Y=(X-hip); drift=hip[:,0]; ph=((T[I]-t0)/P)%1; base=ph.copy()
    # what is seen, not the joints: one leg is taken for the other one when they pass
    d0=np.median(drift,0); U=[]
    for i,h in zip(I,drift): q=moved(c.D[i],(d0[0]-h[0])*FX,(d0[1]-h[1])*FY).astype(np.float32); q=cv2.resize(q*(q[...,3:]/255.),None,fx=.125,fy=.125,interpolation=cv2.INTER_AREA); U.append(cv2.GaussianBlur(q,(0,0),1.2).ravel())
    U=np.stack(U); U-=U.mean(0); u_,s_,_=np.linalg.svd(U,full_matrices=False); Y=u_[:,:9]*s_[:9]; Y=Y/np.sqrt((Y**2).sum(1).mean())*np.sqrt(9.)
    for n in (1,1,2,2,3,3,3,4,4):
        # the best moment for each of them, but the clock goes on evenly, or nearly so
        f=curve(ph,Y,n); G=120; F_=f(np.arange(G)/G); E_=((F_[None]-Y[:,None])**2).sum(2)*1.6; dt=np.diff(T[I])/P*G; V=E_[0]+((np.arange(G)/G-base[0]+.5)%1-.5)**2/.15**2; B_=[]
        for i in range(1,len(I)):
            step=np.arange(max(2,int(dt[i-1]*.45)),int(dt[i-1]*1.8)+2); c_=np.stack([np.roll(V,k)+.5*((k-dt[i-1])/(.24*dt[i-1]))**2 for k in step]); b_=c_.argmin(0); B_.append((np.arange(G)-step[b_])%G); V=c_.min(0)+E_[i]
        k=int(V.argmin()); ph=[k]
        for b_ in B_[::-1]: k=int(b_[k]); ph.append(k)
        ph=np.array(ph[::-1])/G; w=np.arange(-2,3) # finer than the grid
        D=np.stack([((f((ph+u/G/2)%1)-Y)**2).sum(1) for u in w],1); ph=(ph+w[D.argmin(1)]/G/2)%1
    f=curve(ph,Y,4); off=np.sqrt(((f(ph)-Y)**2).sum(1))*6; g=curve(ph,drift,2); lo=np.stack([np.poly1d(np.polyfit(T[I],drift[:,b]-g(ph)[:,b],2))(T[I]) for b in range(2)],1); shift=g(ph)-drift # where the hips are at that moment of every other cycle
    return c,P,sorted((float(a),int((T[i]-t0)//P),i,float(T[i]),(float(u[0]),float(u[1])),float(o)) for a,i,u,o in zip(ph,I,shift,off))
def small(d): return cv2.resize(d.astype(np.float32)*(d[...,3:]/255.),None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA)
def path(R,D,how='time',least=.012,most=.17):
    "those that follow each other with the least effort, once round"
    n=len(R); f=[small(d) for d in D]; a=np.array([r[0] for r in R]); C=np.full((n,n),np.inf)
    for i in range(n):
        for j in range(n):
            g=(a[j]-a[i])%1
            if least<=g<=most: v=max(0,np.abs(f[i]-f[j]).mean()-3); C[i,j]={'change':v**3+.2*R[j][5]**2,'time':(g/.04)**2+.03*v**2+.003*R[j][5]**2,'both':(g/.05)**2+.1*v**2+.003*R[j][5]**2}[how] # rather many small steps than a large one, but two that are nearly the same are never quite the same
    best=None
    for s in [i for i in range(n) if a[i]<.09]:
        V=np.full(n,np.inf); V[s]=0; B=[None]*n; order=sorted(range(n),key=lambda i:(a[i]-a[s])%1); end=(np.inf,None)
        for i in order:
            if not np.isfinite(V[i]): continue
            for j in order:
                if j==s:
                    if (a[s]-a[i])%1<=most and i!=s and V[i]+C[i,s]<end[0]: end=(V[i]+C[i,s],i)
                elif (a[j]-a[s])%1>(a[i]-a[s])%1 and V[i]+C[i,j]<V[j]: V[j]=V[i]+C[i,j]; B[j]=i
        if best is None or end[0]<best[0]:
            q=[end[1]]
            while q[-1]!=s: q.append(B[q[-1]])
            best=(end[0],q[::-1])
    return best[1],f
def make(p,s,n=40,limit=3200,b=None,how=None):
    if how is None: # the way in which it moves most evenly
        A=[make(p,s,n,limit,b,h) for h in ('time','change','both')]; return min(A,key=lambda q:q[3])
    way=how
    from build import joints,jat,round_
    c,P,R=gathered(p,s,early=EARLY[s]-12); D=[moved(c.D[r[2]],r[4][0]*FX,r[4][1]*FY) for r in R]; Q,f=path(R,D,way); Jr=joints(c); a=np.array([R[i][0] for i in Q]); E=[e for e in beats(c) if e[0]>=EARLY[s]-12]
    # it begins when his left foot comes down
    T=np.array([r[3] for r in R]); A=np.array([r[0] for r in R]); o=np.argsort(T); T,A=T[o],np.unwrap(A[o]*2*np.pi)/2/np.pi; q=[np.interp(e[0],T,A)-(0 if e[1]=='L' else .5) for e in E if T[0]<=e[0]<=T[-1]]; zero=np.angle(np.mean(np.exp(2j*np.pi*np.array(q))))/2/np.pi
    # as much happens from each drawing to the next one: half by the clock, half by what changes; and his feet come down after equal times
    m=len(Q); g=np.array([(R[Q[(k+1)%m]][0]-R[Q[k]][0])%1 for k in range(m)]); d=np.array([max(1.,np.abs(f[Q[k]]-f[Q[(k+1)%m]]).mean()-2.5) for k in range(m)]); w=.4*g/g.sum()+.6*d/d.sum(); new=np.concatenate([[0],np.cumsum(w)]); a0=a[0]; old=np.concatenate([[0],np.cumsum(g)])
    to=lambda t:float(np.interp((t-a0)%1,old,new)); z0=to(zero); z1=(to(zero+.5)-z0)%1; back=lambda t:(z0+(t/.5*z1 if t<.5 else z1+(t-.5)/.5*(1-z1)))%1; A_=new[:-1]
    ph=[back(k/n) for k in range(n)]; J=[]; JJ=[]; how=[]; K=[]
    for t in ph:
        k=int(np.searchsorted(A_,t,'right'))-1; i,j=Q[k%m],Q[(k+1)%m]; u=(t-A_[k])/w[k]; Ji,Jj=[Jr[int(round(R[z][3]))]+np.array(R[z][4])[None] for z in (i,j)]; K.append(Ji*(1-u)+Jj*u)
        if u<.09: how.append(D[i])
        elif u>.91: how.append(D[j])
        else: how.append(len(J)); J.append((D[i],D[j],float(u))); JJ.append((Ji,Jj))
    G=mid.between(J); S=list(mid.score)
    # where a leg goes far it is torn at some moments and whole a little earlier or later, or when both are looked at mirrored or half as large
    from clean import marks,judge
    M_=[(marks(x),marks(y)) for x,y,_ in J]; bad_=lambda k,q:float(judge([M_[k][0],marks(q),M_[k][1]],[0,2])[1]); B_=[bad_(k,q) for k,q in enumerate(G)]
    for less_,flip,du in [(1,0,0)]+[(l_,f_,d_) for d_ in (0,.1,-.1,.2,-.2) for l_ in (1,2) for f_ in (0,1)][1:]:
        far_=[k for k,v in enumerate(B_) if v>.35 and .05<J[k][2]+du<.95 and v>.35+4*abs(du)]
        if not far_: continue
        g_=mid.between([((J[k][0][:,::-1].copy(),J[k][1][:,::-1].copy()) if flip else J[k][:2])+(J[k][2]+du,) for k in far_],2,less_)
        for k,q in zip(far_,g_):
            q=q[:,::-1].copy() if flip else q; e=bad_(k,q)+4*abs(du)
            if e<B_[k]-.1: B_[k]=e; G[k]=q
    from mend import snap
    for k,v in enumerate(B_):
        if v>1.4: G[k]=snap(J[k][0],J[k][1],JJ[k][0],JJ[k][1],(c.x0,c.y0),[J[k][2]])[0] # as he was, and from half of the way on as he will be
    S=[0.]*len(G); print('   torn',[(k,round(v,1)) for k,v in enumerate(B_) if v>.35])
    O=hold([h if not isinstance(h,int) else G[h] for h in how],[0. if not isinstance(h,int) else S[h] for h in how],limit); held=hold.count; g=[small(d) for d in O]; st=[float(np.abs(g[i]-g[(i+1)%n]).mean()) for i in range(n)]
    score_=float(np.square(st).sum()+max(st)**2*6+held*60); print('%s %s %s %.0f: %d of %d drawings used, zero %.3f, held %d, steps %s'%(p,s,way,score_,len(Q),len(R),zero,held,' '.join('%.0f'%v for v in st)),flush=True)
    return [put(d,c.x0,c.y0,b) for d in O] if b is not None else O,round_(np.stack(K),6),[R[i] for i in Q],score_
def newer(name):
    "the run of out/<name>.npz as it was gathered: D, J"
    f='/home/claude/work/drawn/out/runs/%s.npz'%name
    if not os.path.exists(f): return None
    z=np.load(f); return z['D'],z['J']
if __name__=='__main__' and sys.argv[1]=='build':
    os.makedirs('/home/claude/work/drawn/out/runs',exist_ok=True)
    for a in sys.argv[2:]:
        p,s=a.split('_'); b=np.load('/home/claude/work/drawn/out/%s.npz'%a)['box']; O,K,Q,_=make(p,s,b=[int(v) for v in b]); np.savez_compressed('/home/claude/work/drawn/out/runs/%s.npz'%a,D=np.stack(O),J=K.astype(np.float32)); print(a,'built of',[r[2] for r in Q],flush=True)
if __name__=='__main__' and sys.argv[1]=='try':
    rows=[]
    for z in sys.argv[3:]:
        p,s=z.split('_'); O,K,Q,_=make(p,s); T=[]
        for i,q in enumerate(O):
            q=q.astype(np.float32); g=(q[...,:3]*(q[...,3:]/255)+np.float32((92,86,96))*(1-q[...,3:]/255)).astype(np.uint8)[...,::-1]; g=np.ascontiguousarray(cv2.resize(g,None,fx=.28,fy=.28,interpolation=cv2.INTER_AREA)); cv2.putText(g,'%d'%i,(2,11),0,.36,(255,255,255),1); T.append(g)
        k=1900//T[0].shape[1]
        while len(T)%k: T.append(np.zeros_like(T[0]))
        y=np.vstack([np.hstack(T[j:j+k]) for j in range(0,len(T),k)]); rows.append(np.pad(y,((0,6),(0,1900-y.shape[1]),(0,0))))
    cv2.imwrite(sys.argv[2],np.vstack(rows),[1,88])
if __name__=='__main__' and sys.argv[1]=='sheet':
    rows=[]
    for a in sys.argv[3:]:
        p,s=a.split('_'); c,P,R=gathered(p,s); print(a,'%.2f for a cycle, %d drawings'%(P,len(R)),'moved %s'%np.round(np.abs([r[4] for r in R]).max(0),1)); D=[moved(c.D[r[2]],r[4][0]*FX,r[4][1]*FY) for r in R]
        f=[cv2.resize(d.astype(np.float32)*(d[...,3:]/255.),None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA) for d in D]; print('   steps',' '.join('%.0f'%float(np.abs(f[i]-f[(i+1)%len(f)]).mean()) for i in range(len(f)))); print('   gaps',' '.join('%.0f'%(1000*((R[(i+1)%len(R)][0]-R[i][0])%1)) for i in range(len(R)))); T=[]
        for r,q in zip(R,D):
            q=q.astype(np.float32); g=(q[...,:3]*(q[...,3:]/255)+np.float32((92,86,96))*(1-q[...,3:]/255)).astype(np.uint8)[...,::-1]; g=np.ascontiguousarray(cv2.resize(g,None,fx=.28,fy=.28,interpolation=cv2.INTER_AREA)); cv2.putText(g,'%.2f %d'%(r[0],r[2]),(2,11),0,.36,(255,255,255),1); T.append(g)
        n=1900//T[0].shape[1]
        while len(T)%n: T.append(np.zeros_like(T[0]))
        z=np.vstack([np.hstack(T[j:j+n]) for j in range(0,len(T),n)]); rows.append(np.pad(z,((0,6),(0,1900-z.shape[1]),(0,0))))
    cv2.imwrite(sys.argv[2],np.vstack(rows),[1,88])
