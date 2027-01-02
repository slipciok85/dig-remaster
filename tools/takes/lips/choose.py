"""python3 choose.py [parts.pkl] : of what parts.py has found the likely one, without going to and fro, even from drawing to drawing, and how much of it is seen -> faces.pkl"""
import sys; sys.path.insert(0,'/home/claude/work/lips')
from parts import *
from scipy.signal import savgol_filter
HI={0:.90,1:.92,2:.92}; LO={0:.86,1:.87,2:.87}; SILENT=(.92,.88)
SAME={0:(.955,.93),1:(.955,.93),2:(.972,.955),3:(.95,.93),4:(.95,.93),5:(.95,.93)} # how much the whole face has to be that of the standing one: to begin with, and to go on
WHOLE={}
def path(C,loop,prior,mid,head):
    "one candidate for each drawing: as much alike as possible, seldom from another side, and never far from where it was"
    n=len(C); INF=1e9; cost=[None]*n; back=[None]*n
    def at(c): # the middle of the part in the drawing, from the head
        return (np.linalg.inv(c[2])@[*mid[c[0]],1])[:2]
    P=[[at(c)-head[j] for c in C[j]] for j in range(n)]; prev=None
    for j in range(n):
        e=[-c[1]-(.04 if c[0]==prior[j] else 0) for c in C[j]]+[-.35] # the last one: none at all
        if prev is None: cost[j]=e; back[j]=[0]*len(e)
        else:
            k=prev; r=[];b=[]
            for a in range(len(e)):
                best=(INF,0)
                for q in range(len(cost[k])):
                    z=cost[k][q]
                    if a<len(C[j]) and q<len(C[k]): z+=(.35 if C[j][a][0]!=C[k][q][0] else 0)+.10*max(0,np.hypot(*(P[j][a]-P[k][q]))-1.2)
                    elif (a<len(C[j]))!=(q<len(C[k])): z+=.25
                    if z<best[0]: best=(z,q)
                r.append(e[a]+best[0]); b.append(best[1])
            cost[j]=r; back[j]=b
        prev=j
    k=int(np.argmin(cost[-1])); o=[None]*n
    for j in range(n-1,-1,-1): o[j]=C[j][k] if k<len(C[j]) else None; k=back[j][k]
    return o
def runs(on,loop):
    n=len(on)
    if all(on): return [(0,n)]
    s=next(i for i in range(n) if not on[i]) if loop else 0; R=[]; i=0
    while i<n:
        j=(s+i)%n
        if on[j]:
            k=i
            while k<n and on[(s+k)%n]: k+=1
            R.append((s+i,s+k)); i=k
        else: i+=1
    return R
def settle(i,r,t,R):
    cc=WHOLE[i][0]; same=SAME[t['person']]; n=r['n']; loop=r['loop'] and t['kind']!=17; out=dict(m=np.zeros((n,3,2,3),np.float32),sight=np.zeros((n,3),int),share=np.zeros((n,3),int),quiet=np.zeros(n,int),lids=np.zeros(n,int),gone=np.zeros(n),score=np.zeros((n,3)))
    sil=np.zeros(n)
    for b in range(3):
        C=r['cand'][b]; mid={v:R.mid[v,b] for v in range(3) if R.box[v,b] is not None}; o=path(C,loop,r['sight'],mid,r['head'])
        sc=np.array([0 if c is None else c[1] for c in o]); on=(sc>=HI[b])&(cc>=same[0]); lo=(sc>=LO[b])&(cc>=same[1])
        for _ in range(n): # goes on while it is nearly as good
            new=on|(lo&(np.roll(on,1)|np.roll(on,-1)))
            if not loop: new[0]=on[0]|(lo[0]&on[min(1,n-1)]); new[-1]=on[-1]|(lo[-1]&on[max(0,n-2)])
            if (new==on).all(): break
            on=new
        v=np.array([-1 if c is None else c[0] for c in o]); A=[None if c is None else c[2] for c in o]
        # gaps of a few drawings are closed
        for a,e in runs(~on,loop):
            if e-a<=(8 if t['kind'] in (1,15) else 4) and (loop or (a>0 and e<n)) and on[(a-1)%n] and on[e%n] and v[(a-1)%n]==v[e%n] and sc[[k%n for k in range(a,e)]].min()>(.5 if t['kind'] in (1,15) else .8):
                B0,B1=A[(a-1)%n],A[e%n]
                for k in range(a,e): u=(k-a+1)/(e-a+1); A[k%n]=B0*(1-u)+B1*u; v[k%n]=v[e%n]; on[k%n]=True
        for a,e in runs(on,loop):
            K=[k%n for k in range(a,e)]
            if e-a<6 and not (not loop and (a==0 or e==n) and e-a>=3): on[K]=False; continue
            # pieces seen from the same side are made even by themselves
            st=0
            for q in range(1,len(K)+1):
                if q==len(K) or v[K[q]]!=v[K[st]]:
                    Z=K[st:q]; X=np.array([np.linalg.inv(A[k])[:2] for k in Z]); M0=mid[v[Z[0]]]; w=min(len(Z)-(1-len(Z)%2),9)
                    # the place of its middle, and what turns and stretches it
                    c=np.array([x@[*M0,1] for x in X]); l=X[:,:,:2]; whole=loop and len(Z)==n
                    if w>=5: c=savgol_filter(c,w,2,axis=0,mode='wrap' if whole else 'interp'); l=nd.gaussian_filter1d(nd.median_filter(l,(5,1,1),mode='wrap' if whole else 'nearest'),2.,axis=0,mode='wrap' if whole else 'nearest')
                    for k,c_,l_ in zip(Z,c,l): y=np.eye(3); y[:2,:2]=l_; y[:2,2]=c_-l_@np.array(M0); A[k]=np.linalg.inv(y)
                    st=q
            sh=np.full(len(K),255.)
            if not (loop and len(K)==n):
                for d in range(3):
                    if d<len(K):
                        if loop or a>0: sh[d]=min(sh[d],(d+1)*64)
                        if loop or e<n: sh[len(K)-1-d]=min(sh[len(K)-1-d],(d+1)*64)
            for k,z in zip(K,sh): out['m'][k,b]=A[k][:2]; out['sight'][k,b]=v[k]; out['share'][k,b]=int(z)
        out['score'][:,b]=sc
        if b: # only its colours
            for k in range(n):
                if not out['share'][k,b] and o[k] is not None and sc[k]>.6: out['m'][k,b]=o[k][2][:2]; out['sight'][k,b]=o[k][0]
        if b==0: sil=np.array([0 if c is None else max(c[4][:2]) for c in o]); mouth_on=on.copy()
        else: out.setdefault('open',[]).append(np.array([np.nan if c is None else max(c[4][0],c[4][1],c[4][2])-c[4][3] for c in o]))
    # both eyes or none, where both can be seen
    for k in range(n):
        if all(R.box[int(out['sight'][k,1 if out['share'][k,1] else 2]),b] is not None for b in (1,2)): out['share'][k,1:]=out['share'][k,1:].min()
    # while he says nothing his mouth is the shut one, but only where it is drawn like that
    q=(out['share'][:,0]>0)&(sil>=SILENT[0]); lo_=(out['share'][:,0]>0)&(sil>=SILENT[1])
    for _ in range(n):
        new=q|(lo_&((np.roll(q,1)|np.roll(q,-1)) if loop else (np.r_[False,q[:-1]]|np.r_[q[1:],False])))
        if (new==q).all(): break
        q=new
    q=nd.binary_closing(np.r_[q,q,q],np.ones(5))[n:2*n] if loop else nd.binary_closing(np.pad(q,6,mode='edge'),np.ones(5))[6:-6]; q&=out['share'][:,0]>0; w=np.zeros(n)
    for a,e in runs(q,loop):
        if e-a<6 and not (a==0 or e==n): continue
        K=[k%n for k in range(a,e)]; sh=np.full(len(K),255.)
        if not (loop and len(K)==n):
            for d in range(4):
                if d<len(K):
                    if loop or a>0: sh[d]=min(sh[d],(d+1)*51)
                    if loop or e<n: sh[len(K)-1-d]=min(sh[len(K)-1-d],(d+1)*51)
        for k,z in zip(K,sh): w[k]=min(z,out['share'][k,0])
    out['quiet']=w.astype(int); out['share'][:,0]=np.where(out['share'][:,0]>0,255,0); out['silent']=sil
    # the stretch around the first drawing in which everything is as it should be
    full=(out['share'][:,0]==255)&(out['share'][:,2]==255)&(cc>=(.967 if t['person']%3<2 else .993)); a=b_=0
    while a<n-1 and full[a+1]: a+=1
    while b_<n-1-a and full[-b_-1]: b_+=1
    out['calm']=(-b_,a) if full[0] else (0,0)
    # shut eyes in the drawing itself
    if 'open' in out:
        z=np.nanmean(np.stack(out.pop('open')),0) if t['kind']==17 else np.ones(n); z=np.where(np.isnan(z),1,z); s_=nd.median_filter(z,7,mode='nearest')<-.06; s_=nd.binary_opening(s_,np.ones(5)); out['lids']=np.where(s_,2,0)
    return out
def jaws(F,t,o,R,loop):
    "how far the jaw is down: where the edge of the chin lies below its place"
    n=t['n']; gone=np.zeros(n); cc=np.zeros(n); g=lambda f:np.ascontiguousarray(cv2.GaussianBlur(((f[...,:3]@np.float32((.3,.55,.15)))+110*(1-f[...,3]/255)).astype(np.float32),(0,0),.8)); ref={}
    for k in range(n):
        if not o['share'][k,0]: continue
        v=int(o['sight'][k,0])
        if v not in ref: q=table.FACES[PEOPLE[t['person']],SIGHT[v]]; ch=np.array(q['chin'],float)-.5; x0=int(ch[2,0]-1); x1=int(min(ch[3,0]+2,x0+24)); y=int(round((ch[2,1]+ch[3,1])/2)); f=g(R.P.face[v]); ref[v]=(np.ascontiguousarray(f[y-6:y+4,x0:x1]),x0,x1,y)
        r,x0,x1,y=ref[v]; f=g(F.face(k,o['m'][k,0])); z=cv2.matchTemplate(np.ascontiguousarray(f[y-8:y+14,x0-2:x1+2]),r,cv2.TM_CCOEFF_NORMED).max(1)-.012*np.abs(np.arange(13)-2); j=int(z.argmax()); d=0.
        if 0<j<len(z)-1: u=z[j-1]-2*z[j]+z[j+1]; d=.5*(z[j-1]-z[j+1])/u if abs(u)>1e-6 else 0
        gone[k]=j-2+np.clip(d,-.5,.5); cc[k]=z.max()
    e=np.where((cc>=.55)&(o['share'][:,0]>0),gone,np.nan); ok=~np.isnan(e)
    if not ok.any(): return np.zeros(n)
    x=np.arange(n); e=np.interp(x,x[ok],e[ok]); m='wrap' if loop else 'nearest'; return np.clip(nd.gaussian_filter1d(nd.median_filter(e,5,mode=m),.8,mode=m),0,10)
def one(a):
    i,r,w=a; WHOLE[i]=w; T=Takes(); t=T.T[i]; R=Refs(T,t['person']); o=settle(i,r,t,R); F=Film(T,t); o['gone']=jaws(F,t,o,R,r['loop'] and t['kind']!=17); o.update(id=i,n=t['n'],w=t['w'],h=t['h'],x0=t['x0'],y0=t['y0']); return o
if __name__=='__main__':
    O=pickle.load(open(sys.argv[1] if len(sys.argv)>1 else 'parts.pkl','rb'))
    W=pickle.load(open(sys.argv[2] if len(sys.argv)>2 else 'whole.pkl','rb'))
    with mp.Pool(2,maxtasksperchild=10) as Q: L=sorted(Q.imap_unordered(one,[(i,r,W[i]) for i,r in O.items()]),key=lambda o:o['id'])
    T=Takes(); pickle.dump(L,open('faces.pkl' if len(sys.argv)<2 else 'faces_try.pkl','wb')); import collections; D=collections.defaultdict(lambda:np.zeros(5))
    for o in L: t=T.T[o['id']]; D[('suit ' if t['person']>2 else '')+KIND[t['kind']]+' '+SIGHT[t['sight']]]+=[o['n'],(o['share'][:,0]>0).sum(),(o['quiet']>0).sum(),(o['share'][:,1]>0).sum(),(o['share'][:,2]>0).sum()]
    for o in L:
        t=T.T[o['id']]
        if t['kind'] in (1,15): print(o['id'],PEOPLE[t['person']],KIND[t['kind']],SIGHT[t['sight']],'calm from %d to %d'%o['calm'])
    for k in sorted(D): print('%-20s drawings %5d mouth %3d%% while silent %3d%% far eye %3d%% near eye %3d%%'%(k,D[k][0],*(100*D[k][1:]/D[k][0])))
