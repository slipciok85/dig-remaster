"""bake.py : where a drawing between two poses is a smear, the clear head of the nearest good drawing takes its place, moved along with the body. The cut runs where both drawings are alike."""
from change import *
from choose import runs,savgol_filter,nd,table
from frame import rim
from parts import TR,Refs,Look,ncc
def simil(D):
    "the nearest way that only moves and turns, and hardly stretches"
    u,s,v=np.linalg.svd(D[:2,:2]); R=u@v; k=float(np.clip(s.mean(),.95,1.05)); o=np.eye(3); o[:2,:2]=R*k; return o
class Heads:
    def __init__(s,T,t):
        s.F=Film(T,t); s.t=t; s.P=Stand(T,t['person']); s.big={v:(cv2.dilate(s.P.mask[v],np.ones((15,15),np.uint8))) for v in range(3)}
        for v in range(3):
            L=line_of(t['person'],v); s.big[v][int(L[:,1].min()-6):int(L[:,1].max()+9),int(L[0,0]-4):int(L[-1,0]+5)]=255
    def rgba(s,j,size=None):
        d,x,y=s.F.q[j]; d=d.astype(np.float32); d[...,:3]*=d[...,3:]/255.; return d,x,y
    def moved(s,k,D,j):
        "drawing k as it looks in the frame of drawing j; D: from the pixels of j to those of k"
        d,x,y=s.rgba(k); e,X,Y=s.F.q[j]; M=TR(-x,-y)@D@TR(X,Y); return cv2.warpAffine(d,M[:2].astype(np.float32),(e.shape[1],e.shape[0]),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
def seam(a,b,c,rin,rout=96,N=144):
    "a closed line around c along which a and b differ least. rin: how near it may come, for each of the N directions. -> radius for each direction, mean difference on it"
    th=np.arange(N)*2*np.pi/N; r=np.arange(rout,dtype=np.float32); X=(c[0]+np.cos(th)[:,None]*r).astype(np.float32); Y=(c[1]+np.sin(th)[:,None]*r).astype(np.float32); d=cv2.GaussianBlur(np.abs(a-b).max(2),(0,0),1.); Z=cv2.remap(d,X,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=60); Z=Z+.02*r; Z[r[None]<rin[:,None]]=1e4
    def run(start):
        C=Z[0].copy(); 
        if start is not None: C=np.where(np.abs(r-start)<=2,C,1e6)
        B=np.zeros((N,rout),np.int16)
        for i in range(1,N):
            S=np.stack([np.r_[np.full(s_,1e6),C[:-s_]] if s_>0 else np.r_[C[-s_:],np.full(-s_,1e6)] if s_<0 else C for s_ in range(-4,5)])+np.abs(np.arange(-4,5))[:,None]*.8; q=S.argmin(0); C=S[q,np.arange(rout)]+Z[i]; B[i]=np.arange(rout)-(q-4)
        if start is not None: C=np.where(np.abs(r-start)<=3,C,1e6)
        e=int(C.argmin()); p=[e]
        for i in range(N-1,0,-1): e=int(np.clip(B[i][e],0,rout-1)); p.append(e)
        return np.array(p[::-1]),float(C.min())
    p,_=run(None); p,_=run(p[N//2] if False else p[0]); return p,float(np.mean([Z[i,p[i]]-.02*p[i] for i in range(N)])),float(np.percentile([Z[i,p[i]]-.02*p[i] for i in range(N)],90))
def cover(p,c,shape,N=144,soft=2.2):
    y,x=np.mgrid[0:shape[0],0:shape[1]].astype(np.float32); dx,dy=x-c[0],y-c[1]; r=np.hypot(dx,dy); a=(np.arctan2(dy,dx)%(2*np.pi))*N/(2*np.pi); i=a.astype(int)%N; f=a-np.floor(a); q=nd.gaussian_filter1d(p.astype(float),1.,mode='wrap'); R=q[i]*(1-f)+q[(i+1)%N]*f; return np.clip((R-r)/soft+.5,0,1)
def follow(H,M0,v,a,idx):
    "from drawing a on through idx: way to the face for each"
    o=[]; m=M0; k=a; prev=None
    for j in idx:
        cc,w=step(H.F,k,m[:2],j,H.big[v],None if prev is None else prev@m)
        if w is None or cc<.8 or not okay(w[:2],H.P.m[v][:2]): break
        prev=w@np.linalg.inv(m); prev=(prev+np.eye(3))/2; m=w; o.append((j,m.copy(),1000*(1-cc))); k=j
    return o
def face_rin(H,A,v,c,N=144):
    "the face itself lies within the line"
    m=H.P.mask[v]; m=cv2.dilate(m,np.ones((5,5),np.uint8)); cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); p=max(cs,key=len)[:,0].astype(float); q=(np.linalg.inv(A)@np.c_[p,np.ones(len(p))].T)[:2].T-c; a=((np.arctan2(q[:,1],q[:,0])%(2*np.pi))*N/(2*np.pi)).astype(int)%N; r=np.zeros(N); np.maximum.at(r,a,np.hypot(q[:,0],q[:,1])); r=nd.maximum_filter1d(r,5,mode='wrap'); return np.minimum(r,92)
def skin(d,tone):
    "where skin is: d multiplied, tone the colour of his"
    c=d[...,:3]; return (d[...,3]>200)&(np.abs(c-tone).max(2)<46)
def plan(H,f,reach=22):
    "for each smeared drawing: which clear one, the way there, the cut"
    t=H.t; n=t['n']; N=n; loop=t['kind'] in (2,3); q=3 if loop else 1; exact=(f['share'][:,2]>=255); exact=(nd.binary_opening(np.r_[exact,exact,exact],np.ones(3))[n:2*n] if loop else nd.binary_opening(np.pad(exact,3,mode='edge'),np.ones(3))[3:-3]); out={}
    if not exact.any(): return {},exact,np.zeros(n,bool)
    A={k:A3(f['m'][k,2]) for k in range(n) if exact[k]}; S={k:int(f['sight'][k,2]) for k in A}; good={k:min(f['score'][k,2],f['score'][k,1] if f['share'][k,1]>0 else 1,f['score'][k,0] if f['share'][k,0]>0 else .9)+f.get('silent',np.ones(n))[k]*.5 for k in A}
    ix=lambda j:j%n if loop else j
    def gaps(c): return [(a,e) for a,e in runs(~c,loop) if e-a<n]
    def best(k0,d): # the clearest one at that end of the stretch
        c=[ix(k0+d*z) for z in range(8) if (loop or 0<=k0+d*z<n)]; r=[]
        for z,k in enumerate(c):
            if k not in A: break
            r.append((good[k]-.004*z,k,z))
        return max(r)[1:] if r else (k0,0)
    ch=np.full(n,99.); W={}; VV={}
    for a,e in gaps(exact):
        for k0,idx in (((a-1),range(a,e)),(e,range(e-1,a-1,-1))):
            if not loop and not 0<=k0<n: continue
            k0=ix(k0); L=follow(H,A[k0],S[k0],k0,[ix(j) for j in idx])
            for j,m,c in L:
                ch[j]=min(ch[j],c) if j in W else c
                if j not in W: W[j]=m; VV[j]=S[k0]
    held=(~exact)&(nd.median_filter(ch,5,mode='nearest')<.5)&(nd.maximum_filter1d(ch,5,mode='nearest')<2.2); held=nd.binary_opening(held,np.ones(6)) if not loop else np.zeros(n,bool)
    clear_=exact|held; G=dict(W); G.update(A); V=dict(VV); V.update(S)
    for a,e in gaps(clear_):
        def prepare(k0,d):
            if not loop and not 0<=k0<n: return {}
            k0=ix(k0)
            if k0 not in G: return {}
            k,z=best(k0,-d) if exact[k0] else (k0,0); idx=[ix(k+d*u) for u in range(1,z+1)]+[ix(k0+d*u) for u in range(1,min(e-a,reach)+1)]; L=follow(H,G[k],V[k],k,idx); o={}; L=L[z:]
            if not L: return o
            D=[np.linalg.inv(G[k])@m for _,m,_ in L]; u0=(np.linalg.inv(G[k])@[64,62,1]) # where the middle of his face was
            U=np.array([(np.linalg.inv(m)@[64,62,1])[:2] for _,m,_ in L]); an=np.array([np.arctan2(simil(x)[1,0],simil(x)[0,0]) for x in D]); k_=np.array([np.hypot(simil(x)[1,0],simil(x)[0,0]) for x in D]); w=min(len(L)-(1-len(L)%2),7)
            if w>=5: U=savgol_filter(U,w,2,axis=0); an=savgol_filter(an,w,2); k_=savgol_filter(k_,w,1)
            tone=None
            for (j,m,_),u,x,s_ in zip(L,U,an,k_):
                Z=np.eye(3); Z[:2,:2]=s_*np.array([[np.cos(x),-np.sin(x)],[np.sin(x),np.cos(x)]]); Z[:2,2]=u0[:2]-Z[:2,:2]@u; b=H.moved(k,Z,j); g,X,Y=H.rgba(j); c_=u-(X,Y); rin=face_rin(H,G[k]@Z,V[k],u); p,av,hi=seam(g,b,c_,rin); w_=cover(p,c_,g.shape[:2]); mk=cv2.warpAffine(H.P.mask[V[k]],(np.linalg.inv(G[k]@Z@TR(X,Y)))[:2].astype(np.float32),(g.shape[1],g.shape[0]))>0
                un=ncc(gray(g)[mk],gray(b)[mk]) if mk.sum()>50 else 0
                if tone is None: tone=np.median(b[mk&(b[...,3]>250)][:,:3],0) if (mk&(b[...,3]>250)).any() else np.float32((230,140,105))
                far=~(cv2.dilate(mk.astype(np.uint8),np.ones((9,9)))>0); lost=int(nd.binary_opening((w_>.5)&far&skin(g,tone)&~skin(b,tone),np.ones((3,3))).sum()); odd=int(nd.binary_opening((w_>.5)&far&skin(b,tone)&~skin(g,tone),np.ones((3,3))).sum()) # a hand that would be cut off, or one that is not there
                o[j]=dict(k=k,Z=Z,A=G[k]@Z,av=av,hi=hi,w=w_,b=b,like=un,c=c_,lost=lost,odd=odd,clear=bool(exact[k]),bad=lost>45 or odd>45 or av>17 or hi>62)
            return o
        l=prepare(a-1,1); r=prepare(e,-1); J=[ix(j) for j in range(a,e)]; e_=lambda d,j:((1-d[j]['like'])*60+d[j]['av']+(60 if d[j]['bad'] else 0)) if j in d else 110.
        cost=[sum(e_(l,j) for j in J[:z])+sum(e_(r,j) for j in J[z:]) for z in range(len(J)+1)]; z=int(np.argmin(cost))
        for y,j in enumerate(J):
            d=l if y<z else r
            if j in d and not d[j]['bad']: out[j]=d[j]
    # one drawing by itself does not change its head
    on=np.array([j in out or clear_[j] for j in range(n)])
    for j in list(out):
        if sum(1 for z in (-1,1) if 0<=j+z<n and on[j+z])==0: del out[j]
    return out,exact,held
def put(H,j,d):
    "the drawing with the other head: crop, multiplied"
    g,X,Y=H.rgba(j); w=d['w'][...,None]; return g*(1-w)+d['b']*w
def one(a):
    i,f=a; T=Takes(); t=T.T[i]; H=Heads(T,t); o,ex,he=plan(H,f); R={}
    for j,d in o.items():
        g,X,Y=H.rgba(j); r=put(H,j,d); R[j]=dict(k=d['k'],Z=d['Z'],av=d['av'],hi=d['hi'],like=d['like'],clear=d['clear'],x=X,y=Y,px=r.clip(0,255).round().astype(np.uint8),was=H.F.q[j][0],c=d['c'])
    return i,R,ex,he
def pair(i,j,d,both=True):
    c=[int(v) for v in d['c']]; f=lambda q:cv2.copyMakeBorder(on(q),90,90,90,90,cv2.BORDER_CONSTANT,value=(150,120,100))[c[1]+20:c[1]+160,c[0]+20:c[0]+160]; w=d['was'].astype(np.float32); w[...,:3]*=w[...,3:]/255.; im=np.vstack([f(w),f(d['px'].astype(np.float32))]) if both else f(d['px'].astype(np.float32)); cv2.putText(im,'%d:%d<%d'%(i,j,d['k']),(2,11),0,.37,(255,255,255),1,cv2.LINE_AA); cv2.putText(im,'%.0f %.0f %.2f'%(d['av'],d['hi'],d['like']),(2,im.shape[0]-4),0,.35,(255,255,0),1,cv2.LINE_AA); return im
def sheet(ims,cols):
    ims=list(ims)
    while len(ims)%cols: ims.append(np.zeros_like(ims[0]))
    return np.vstack([np.hstack(ims[q:q+cols]) for q in range(0,len(ims),cols)])
if __name__=='__main__':
    B={f['id']:f for f in pickle.load(open('faces_exact.pkl','rb'))}; T=Takes(); test=len(sys.argv)>1
    I=[int(z.split(':')[0]) for z in sys.argv[1:]] or [t['id'] for t in T.T if t['id'] in B and t['kind'] in (0,2,3,4,5,6,7,8,17) and t['sight']<3]
    with mp.Pool(2,maxtasksperchild=6) as Q: O={i:(R,ex,he) for i,R,ex,he in Q.imap_unordered(one,[(i,B[i]) for i in sorted(I,key=lambda i:-B[i]['n'])])}
    pickle.dump(O,open('/dev/shm/m/bake%s.pkl'%('_try' if test else ''),'wb')); print('films',len(O),'heads',sum(len(o[0]) for o in O.values()),'of',sum(B[i]['n'] for i in O),'exact',sum(int(o[1].sum()) for o in O.values()),'held',sum(int(o[2].sum()) for o in O.values()))
    if test:
        L=[]
        for z in sys.argv[1:]: i,st=[int(q) for q in z.split(':')]; L+=[pair(i,j,O[i][0][j]) for j in sorted(O[i][0])[::st]]
        I=sheet(L,18); cv2.imwrite('/dev/shm/m/bake.png',I[...,::-1]); print(I.shape)
