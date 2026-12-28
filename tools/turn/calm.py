"calmer ways: nothing of a creature tears off while it turns into its next picture. calm.py part parts -> /tmp/calmN.pkl: {file: (which, field, cost of all)}"
from sim import *
def known(z):
    q,e,on=z['q'],z['e'],z['on']; d=cv2.dilate(((e>46)&on).astype(np.uint8),np.ones((3,3),np.uint8))>0; return q.astype(np.float32)/4,(on&~d).astype(np.float32)*np.exp(-(e.astype(np.float32)/40)**2),on
def spread(m,w,s):
    "the movement of what is known, smoothed and carried on to where nothing is known"
    out=None; g=s
    for k in range(7):
        W=cv2.GaussianBlur(w,(0,0),g); M=cv2.GaussianBlur(m*w[...,None],(0,0),g)/np.maximum(W,1e-6)[...,None]; a=np.clip(W/.06,0,1)[...,None]
        if out is None: out,have=M*a,a
        else: out,have=out+M*a*(1-have),have+a*(1-have)
        if have.min()>.999: break
        g*=1.9
    return out/np.maximum(have,1e-6)
def middle(m,w,s):
    "a median of what is known around, weighted, then smoothed"
    q=spread(m,w,s); r=np.linalg.norm(m-q,axis=-1); return spread(m,w*np.exp(-(r/2.5)**2)+1e-5*w,s)
def cost(A,C,m,l,base):
    a,b=between(A,C,m,l,.499),between(A,C,m,l,.501); o=[outline(q) for q in (a,b)]; oa,ob=base[1:]
    rag=max((o[0][0]-oa[0])/max(40,oa[0]),(o[1][0]-ob[0])/max(40,ob[0]),0); bits=max(0,o[0][1]-oa[1])+max(0,o[1][1]-ob[1]); jump=float(np.abs(a-b).mean())/base[0]
    size=max(abs(o[0][2]-oa[2])/max(1,oa[2]),abs(o[1][2]-ob[2])/max(1,ob[2]))
    return jump+1.6*rag+.02*bits+.5*max(0,size-.03),jump,rag,bits
def options(z):
    m0,l0,bad=fieldof(z); m,w,on=known(z); yield 'as it was',m0,l0
    if w.sum()<4: yield 'still',m0*0,l0*0; return
    n=l0*0
    for s in (.8,1.5,3,6): yield f'smooth {s}',spread(m,w,s),n
    for s in (3,6): yield f'middle {s}',middle(m,w,s),n
    q=spread(m,w,2.5)
    for k in (.6,.3): yield f'less {k}',q*k,n
    g=(m*w[...,None]).sum((0,1))/w.sum(); yield 'whole',np.broadcast_to(g,m.shape).astype(np.float32).copy(),n; yield 'still',m0*0,n
if __name__=='__main__':
    part,parts=int(sys.argv[1]),int(sys.argv[2]); R={}; fs=sorted(glob.glob('/home/claude/work/side/ways/*.npz'))
    for n,f in enumerate(fs):
        if n%parts!=part: continue
        P=pair(f)
        if P is None: continue
        z,c,pa,pb,box=P; A,C=painted(pa,box),painted(pb,box); base=(max(.3,float(np.abs(A-C).mean())),outline(A),outline(C)); L=[]
        for k,m,l in options(z): L.append((cost(A,C,m,l,base),k,m,l))
        b=min(range(len(L)),key=lambda i:L[i][0][0]+(0 if i else -.02)); R[f]=(L[b][1],L[b][2],L[b][3],[(x[1],x[0]) for x in L])
    pickle.dump(R,open(f'/tmp/calm{part}.pkl','wb')); print(len(R))
