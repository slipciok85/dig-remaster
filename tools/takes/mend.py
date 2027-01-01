"""no drawing that is torn: python3 mend.py [clip ...] looks at what clean.py has found in the packed films and makes those places anew.
First with the network seeing both drawings smaller or mirrored. Where something goes so far that nothing whole comes out of it (an arm that is thrown up, the blade of a shovel)
he is as he was until half of the way and then as he will be, while his body moves on evenly: as cartoons have always done it"""
import sys,os,pickle,subprocess,time; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2
import mid
from clean import marks,judge,film
D_='/home/claude/work/drawn/'; AV=D_+'av1/'; FX,FY=1.10,1.15; BODY=[0,7,8,11,12,23,24,25,26,27,28,29,30,31,32]
def field(Ja,Jb,b,h,w,most=44.):
    "how the body goes from one drawing to the other, everywhere: from the joints of head, trunk and legs"
    at=np.stack([Ja[BODY,0]*FX-b[0],Ja[BODY,1]*FY-b[1]],1); to=np.stack([Jb[BODY,0]*FX-b[0],Jb[BODY,1]*FY-b[1]],1); d=to-at; l=np.hypot(*d.T); d*=np.minimum(1,most/np.maximum(l,1e-3))[:,None]; mid_=(at+to)/2; g=8; X,Y=np.meshgrid(np.arange(0,w+g,g,dtype=np.float32),np.arange(0,h+g,g,dtype=np.float32)); W=1/((X[...,None]-mid_[:,0])**2+(Y[...,None]-mid_[:,1])**2+900.)**1.5; f=(W@d)/W.sum(2,keepdims=True); return cv2.resize(cv2.GaussianBlur(f.astype(np.float32),(0,0),1.2),((w+g-1)//g*g+g,(h+g-1)//g*g+g),interpolation=cv2.INTER_LINEAR)[:h,:w]
def snap(A,B,Ja,Jb,b,us):
    "as he was, and from half of the way on as he will be"
    h,w=A.shape[:2]; f=field(Ja,Jb,b,h,w); X,Y=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32)); P=[mid.pre(q).astype(np.float32) for q in (A,B)]; O=[]
    for u in us:
        q,k=(P[0],-u) if u<.5 else (P[1],1-u); r=cv2.remap(q,X+k*f[...,0],Y+k*f[...,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT); a=r[...,3].clip(0,255); c=np.where(a[...,None]>2,r[...,:3]*255/np.maximum(a[...,None],2),0); O.append(np.dstack([c,np.where(a<8,0,a)]).round().clip(0,255).astype(np.uint8))
    return O
def tight(A,B,m=30): al=np.maximum(A[...,3],B[...,3])>8; ys,xs=np.nonzero(al); return max(0,ys.min()-m),ys.max()+m+1,max(0,xs.min()-m),xs.max()+m+1
def bad(P): return judge([marks(q) for q in P],[0,len(P)-1])
def gap(A,B,Ja,Jb,b,us):
    "whole drawings between these two, for the moments us -> them, and how they were made"
    y0,y1,x0,x1=tight(A,B); a,c=A[y0:y1,x0:x1],B[y0:y1,x0:x1]; fa,fc=a[:,::-1].copy(),c[:,::-1].copy(); best=None
    def back(L): 
        O=[]
        for q in L: o=np.zeros_like(A); o[y0:y1,x0:x1]=q; O.append(o)
        return O
    def go(p,q,t,less,flip): return mid.between([((p[:,::-1].copy(),q[:,::-1].copy()) if flip else (p,q))+(float(v),) for v in t],2,less)
    for less,flip in ((1,1),(2,0),(2,1),(4,0),(4,1)):
        m=go(a,c,(.5,),less,flip)[0]; m=m[:,::-1].copy() if flip else m; s=bad([a,m,c])[1]
        if best is None or s<best[0]: best=(s,m,(less,flip))
        if s<.4: break
    if best[0]<=.8: # the middle is whole: the others lie between it and the ends
        m=best[1]; lo=[u for u in us if u<.5-1e-3]; hi=[u for u in us if u>.5+1e-3]; L=go(a,m,[u*2 for u in lo],1,0) if lo else []; H=go(m,c,[u*2-1 for u in hi],1,0) if hi else []; F=list(L)+([m] if any(abs(u-.5)<=1e-3 for u in us) else [])+list(H)
        if bad([a]+F+[c]).max()<=1: return back(F),'by way of the middle %d%s'%(best[2][0],'m' if best[2][1] else '')
        # one of them alone is not whole: the one beside it
        S=bad([a]+F+[c]); near=[(0.,a)]+[(u,q) for u,q,s in zip(us,F,S[1:-1]) if s<=1]+([(.5,m)] if not any(abs(u-.5)<=1e-3 for u in us) else [])+[(1.,c)]
        if sum(s>1 for s in S)<=1: return back([q if s<=1 else min(near,key=lambda n:abs(n[0]-u))[1] for u,q,s in zip(us,F,S[1:-1])]),'middle, one left out'
    return snap(A,B,Ja,Jb,b,us),'as he was until half of the way (%.1f)'%best[0]
def mend(c,r,show=None):
    z=np.load(D_+'out/act_%s.npz'%c); D,J,b=z['D'],z['J'],[int(v) for v in z['box']]; new=np.load(D_+'t/act/%s.npz'%c)['new']; y=np.load(AV+'act.%s.npz'%c); f=AV+'act.%s.ivf'%c; bx,by,w,h=[int(v) for v in y['box']]; x0,y0=bx-b[0],by-b[1]; F=list(film(f)); first={}; last={}
    for i,k in enumerate(new):
        if k>=0: first.setdefault(int(k),i); last[int(k)]=i
    def full(q): o=np.zeros((h,w,4),np.uint8); e=q[y0:y0+h,x0:x0+w]; o[:e.shape[0],:e.shape[1]]=e; return o
    own=sorted(first); S=r['S']; did=[]
    for k in own: F[k]=full(D[first[k]])
    for p,q in zip(own[:-1],own[1:]):
        if q-p<2 or S[p+1:q].max()<=1: continue
        i,j=last[p],first[q]; us=[(n-p)/(q-p) for n in range(p+1,q)]; G,how=gap(D[i],D[j],J[i],J[j],b,us)
        for n,g in zip(range(p+1,q),G): F[n]=full(g)
        did.append((p,q,how,float(S[p+1:q].max()),float(judge([marks(F[n]) for n in range(p,q+1)],[0,q-p]).max())))
    if not did: return did
    from pack import frame,BLOCK
    t=f[:-4]+'.new.ivf'; o=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','yuv444p','-s','%dx%d'%(w,2*h),'-r','30','-i','-','-c:v','libaom-av1','-crf','26','-b:v','0','-usage','realtime','-cpu-used','6','-g',str(BLOCK),'-keyint_min',str(BLOCK),'-lag-in-frames','0','-row-mt','1','-threads','2','-f','ivf',t],stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    for q in F: o.stdin.write(frame(q).tobytes())
    o.stdin.close(); e=o.stderr.read(); o.wait(); assert o.returncode==0,e.decode()[-400:]
    keep=D_+'torn/'+os.path.basename(f)[:-4]+'.torn.ivf'
    if not os.path.exists(keep): os.rename(f,keep)
    os.replace(t,f); return did
if __name__=='__main__':
    R=pickle.load(open(D_+'match/clean.pkl','rb')); only=sys.argv[1:]; done_=D_+'match/mended.pkl'; MENDED=pickle.load(open(done_,'rb')) if os.path.exists(done_) else {} # what came out of here is as good as it gets
    for c in sorted(R):
        if (only and c not in only) or R[c]['S'].max()<=1 or R[c]['time']!=os.path.getmtime(AV+'act.%s.ivf'%c): continue
        if not only and MENDED.get(c)==R[c]['time']: continue
        t=time.time()
        for d in mend(c,R[c]): print('%-18s %3d-%3d %s: %.1f -> %.1f'%(c,d[0],d[1],d[2],d[3],d[4]),flush=True)
        print('%-18s %d s'%(c,time.time()-t),flush=True); MENDED[c]=os.path.getmtime(AV+'act.%s.ivf'%c); pickle.dump(MENDED,open(done_,'wb'))
