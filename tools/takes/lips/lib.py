"""lib.py : where a face is a smear and no clear head of the same film is near, the most alike clear head out of all films of the same person takes its place.  python3 lib.py film:first:last ... -> /dev/shm/m/lib.pkl  {film: {drawing: as in bake.pkl, with 'film' of the clear head}}"""
from bake import *
FL={i:(set(o[0]),np.asarray(o[1]),np.asarray(o[2])) for i,o in pickle.load(open('/dev/shm/m/R/flags.pkl','rb')).items()} # which drawings of each film have another head, are good, are held
SH=pickle.load(open('sharp.pkl','rb')); BG=np.float32((96,104,116)); C=84 # half a crop
def crop(F,j,c=None,half=C):
    "multiplied colours and cover around the head, and the corner"
    d,x,y=F.q[j]; d=d.astype(np.float32).copy(); d[...,:3]*=d[...,3:]/255.; h=F.h[j] if c is None else c; X,Y=int(round(h[0]))-half,int(round(h[1]))-half; o=np.zeros((2*half,2*half,4),np.float32); a,b=X-x,Y-y; H,W=d.shape[:2]; x0,x1,y0,y1=max(0,a),min(W,a+2*half),max(0,b),min(H,b+2*half)
    if x1>x0 and y1>y0: o[y0-b:y1-b,x0-a:x1-a]=d[y0:y1,x0:x1]
    return o,X,Y
def cloth(d,p):
    "where a drawing shows what he wears, and not himself"
    a=np.maximum(d[...,3:],1)/255.; c=d[...,:3]/a; r,g,b=c[...,0],c[...,1],c[...,2]; on_=d[...,3]>150; navy=(r<75)&(g<75)&(b>35)&(b<130)&(b>r+14)
    if p==0: m=navy
    elif p==1: m=navy|((b>r+6)&(r>85)&(r<185)&(b>110))
    else: m=((b<60)&(r>140)&(g<115)&(r>g+70))|((r>205)&(g>205)&(b>205))|((b>r+30)&(b>80))
    return cv2.morphologyEx((m&on_).astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
def over(d): return d[...,:3]+BG*(1-d[...,3:]/255.)
def library(T,p,D):
    L=[]
    for t in T.T:
        i=t['id']
        if t['person']!=p or i not in SH or t['kind'] not in (0,17) or t['sight']>2: continue
        r=SH[i]; n=t['n']; f=D[i]; R,ex,he=FL[i]; ok=(r[:,0]>=405)&(r[:,2]>.5)&(f['lids']==0)&~np.isin(np.arange(n),list(R)); ok&=(f['quiet']>=255)|((t['kind']==17)&~((f['share'][:,2]>0)&(f['share'][:,0]==0))); J=[j for j in range(1,n-1) if ok[j-1] and ok[j] and ok[j+1]]
        if not J: continue
        pick=[]; last=-99
        for j in J:
            if j-last>=10: pick.append(j); last=j
        F=Film(T,t)
        for j in pick:
            d,X,Y=crop(F,j); L.append(dict(film=i,k=j,px=d,X=X,Y=Y,h=F.h[j],exact=bool(ex[j]),clear=float(r[j,0])))
    return L
def extra(T,S,D):
    L=[]
    for i,k in sorted(S): F=Film(T,T.T[i]); d,X,Y=crop(F,k); L.append(dict(film=i,k=k,px=d,X=X,Y=Y,h=F.h[k],exact=bool(FL[i][1][k]),clear=0.))
    return L
yy,xx=np.mgrid[-C:C,-C:C].astype(np.float32); R_=np.hypot(xx,yy); DISC=np.clip((58-R_)/8,0,1)
def half(a): return cv2.resize(a,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
def turned(l,a,sh=(0,0)):
    M=cv2.getRotationMatrix2D((C-.5,C-.5),a,1.); M[:,2]+=sh; return cv2.warpAffine(l['px'],M.astype(np.float32),(2*C,2*C),flags=cv2.INTER_LINEAR)
ANG=(-30,-20,-10,0,10,20,30)
def templates(L):
    w=half(DISC)[11:-11,11:-11]; o=[]
    for l in L: o.append([cv2.GaussianBlur(half(over(turned(l,a))),(0,0),1.)[11:-11,11:-11] for a in ANG])
    return o,np.dstack([w]*3)
def match(q,TT,w):
    "how alike each head is, the best angle and place"
    z=cv2.GaussianBlur(half(over(q)),(0,0),1.); s=float(w.sum()); r=[]
    for l in TT:
        b=(1e9,0,0,0)
        for a,t in zip(ANG,l):
            m=cv2.matchTemplate(z,t,cv2.TM_SQDIFF,mask=w); v=m.min()
            if v<b[0]: y,x=np.unravel_index(m.argmin(),m.shape); b=(v,a,2*(x-11),2*(y-11))
        r.append((float(np.sqrt(max(b[0],0)/s)),)+b[1:])
    return r
def ecc(l,q,a,dx,dy):
    "refines angle and place"
    A=cv2.getRotationMatrix2D((C-.5,C-.5),a,1.); A[:,2]+=(dx,dy); W=cv2.invertAffineTransform(A).astype(np.float32); W=A.astype(np.float32) # from the clear head to the drawing
    g=lambda d:cv2.cvtColor(over(d).clip(0,255).astype(np.uint8),cv2.COLOR_RGB2GRAY).astype(np.float32)
    try: cc,W=cv2.findTransformECC(g(l['px']),g(q),W,cv2.MOTION_EUCLIDEAN,(3,30,1e-4),(DISC>.5).astype(np.uint8),9)
    except cv2.error: return None
    return cc,W
def work(a):
    i,lo,hi,src=a; T=Takes(); t=T.T[i]; F=Film(T,t); L,TT,w=LIB[t['person']]; st=max(1,min(6,(hi-lo)//3)); J=list(range(lo,hi,st)); J=J+[hi-1] if J[-1]!=hi-1 else J; Q={j:crop(F,j) for j in range(lo,hi)}; M=[match(Q[j][0],TT,w) for j in J]; cst=np.array([[m[0] for m in r] for r in M])
    own=np.array([-2.5 if l['film']==i else 50 if l['film']==382 else 0 for l in L]); cst=cst+own; cst=cst if src is None else cst+np.array([0 if (l['film'],l['k'])==src else 1e3 for l in L]); P=cst[0].copy(); B=[]; SW=9.
    for s in range(1,len(J)): q=int(P.argmin()); sw=P[q]+SW<P; B.append(np.where(sw,q,np.arange(len(L)))); P=np.where(sw,P[q]+SW,P)+cst[s]
    e=int(P.argmin()); path=[e]
    for b in B[::-1]: e=int(b[e]); path.append(e)
    path=path[::-1]; seg=[]; 
    for s,l in enumerate(path):
        if seg and seg[-1][0]==l: seg[-1][1].append(s)
        else: seg.append([l,[s]])
    out={}
    for z,(l,S) in enumerate(seg):
        a0=lo if z==0 else (J[S[0]-1]+J[S[0]]+1)//2; b0=hi if z==len(seg)-1 else (J[S[-1]]+J[S[-1]+1]+1)//2; d=L[l]; js=[J[s] for s in S]; an=np.interp(range(a0,b0),js,[M[s][l][1] for s in S]); dx=np.interp(range(a0,b0),js,[M[s][l][2]+Q[J[s]][1]-F.h[J[s]][0] for s in S]); dy=np.interp(range(a0,b0),js,[M[s][l][3]+Q[J[s]][2]-F.h[J[s]][1] for s in S]); V=[]
        for u,j in enumerate(range(a0,b0)):
            q,X,Y=Q[j]; r=ecc(d,q,an[u],dx[u]+F.h[j][0]-X,dy[u]+F.h[j][1]-Y)
            if r is None: V.append((an[u],dx[u]+F.h[j][0]+C,dy[u]+F.h[j][1]+C,0)); continue
            cc,W=r; c=W@[C-.5,C-.5,1]; V.append((-np.degrees(np.arctan2(W[1,0],W[0,0])),c[0]+X+.5,c[1]+Y+.5,cc))
        V=np.array(V,float); n=len(V); med=lambda x:nd.median_filter(x,5,mode='nearest') if n>=3 else x; wd=min(n-(1-n%2),9); sm=lambda x:savgol_filter(med(x),wd,2) if wd>=5 else med(x); AN,CX,CY=sm(V[:,0]),sm(V[:,1]),sm(V[:,2])
        for u,j in enumerate(range(a0,b0)):
            g,X,Y=F.q[j]; g=g.astype(np.float32).copy(); g[...,:3]*=g[...,3:]/255.; M_=cv2.getRotationMatrix2D((C-.5,C-.5),AN[u],1.); M_[:,2]+=(CX[u]-C-X,CY[u]-C-Y); b=cv2.warpAffine(d['px'],M_.astype(np.float32),(g.shape[1],g.shape[0]),flags=cv2.INTER_LINEAR); c=np.array([CX[u]-X,CY[u]-Y]); p,av,hi_=seam(g,b,c,np.full(144,40.),rout=78); w_=cover(p,c,g.shape[:2]); cl=cv2.dilate(cloth(b,t['person']),np.ones((9,9),np.uint8))>0; w_=np.where(cl&(g[...,3]<40),0,w_)
            Z=np.linalg.inv(A3(M_)); Z=TR(d['X'],d['Y'])@Z@TR(-X,-Y); px=(g*(1-w_[...,None])+b*w_[...,None]).clip(0,255).round().astype(np.uint8); out[j]=dict(film=d['film'],k=d['k'],Z=Z,av=av,hi=hi_,like=V[u,3],clear=d['exact'],x=X,y=Y,px=px,was=F.q[j][0],c=c)
    return i,out,[(L[l]['film'],L[l]['k'],[round(float(cst[s,l]),1) for s in S]) for l,S in seg]
if __name__=='__main__':
    D={f['id']:f for f in pickle.load(open('faces.pkl','rb'))}; T=Takes(); W=[]
    for z in sys.argv[1:]: q=[int(q) for q in z.split(':')]; i,a,b=q[:3]; W.append((i,a,min(b,T.T[i]['n']),tuple(q[3:]) if len(q)>3 else None))
    LIB={}
    for p in sorted({T.T[w[0]]['person'] for w in W}): L=library(T,p,D); have={(l['film'],l['k']) for l in L}; L+=extra(T,{w[3] for w in W if w[3] and T.T[w[0]]['person']==p}-have,D); LIB[p]=(L,)+templates(L); print(PEOPLE[p],'clear heads',len(L),flush=True)
    with mp.Pool(2) as Q:
        R={}
        for i,o,s in Q.imap(work,W): R.setdefault(i,{}).update(o); print(i,min(o),max(o),s,flush=True)
    pickle.dump(R,open('/dev/shm/m/lib.pkl','wb')); print(sum(len(v) for v in R.values()))
