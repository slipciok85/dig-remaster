"""right from one moment of an action to another one that follows it in the game, without standing up in between: python3 bridges.py make -> match/bridges.pkl, av1/act.<who>_<sight>_br<n>.ivf"""
import sys,os,pickle,time,collections; sys.path[:0]=['/home/claude/work/drawn/engine','/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2,mid
from acttakes import SHORT,D_,OUT,moved,pack,ref_of,sight_of,small,AV
import mouths
FULL={0:'low',1:'brink',2:'maggie'}
def seqs(old=False):
    "of every animation and everybody in it: what he does, for how long, and where the ground is"
    from playall import traces,P,A
    import acttable; T,clips=acttable.parts(); M={t['art']:t for t in T}; R=[]
    import seq; by={(p['costume'],p['key']):i for i,p in enumerate(P)}; W={} # by costume and picture: some pictures are in several costumes, and mean something else there
    for c,Q in seq.real().items():
        for r_,a_,d_,L_ in Q:
            S_=tuple((by[c,k],n) for k,n in L_ if (c,k) in by)
            if len(S_)>1: W.setdefault((c,S_),[]).append((a_,d_))
    for (c,S),ad in (traces() if old else W).items():
        per={}
        for i,n in S:
            for (a,ax,ay,sc,fl,cut) in P[i]['parts']:
                t=M.get(a); f=bool(fl)
                if t is None: continue
                if t['does']==4: f=f!=bool(t['mirrored']); t=M.get(t['base'])
                if t is None or t['person']>2: continue # nobody in a suit
                e=sc/P[i]['fine']; L=per.setdefault(t['person'],[]); w=t['w']
                if t['does']==3: q=t['moments'][0]; x,y=q[3],q[4]; key=(clips[q[0]],q[1],None if q[2]==2 else bool(q[2])!=f,q[5])
                else: x,y=t['at']; key=('stands',t['sight'],bool(t['mirrored'])!=f,0)
                g=(ax+e*(w-x if f else x),ay+e*y,e)
                if L and L[-1][0]==key: L[-1][1]+=n
                else: L.append([key,n,g,c])
        R+=list(per.values())
    return R
def pairs():
    C={}
    def add(x,y):
        a,b=x[0],y[0]
        if 'stands' in (a[0],b[0]) or a[0]==b[0] or a[3] or b[3]: return
        fa=bool(a[2]); fb=bool(b[2]) if b[2] is not None else fa; fa=fa if a[2] is not None else fb; sh=((y[2][0]-x[2][0])/x[2][2]*(-1 if fa else 1),(y[2][1]-x[2][1])/x[2][2]); u,v=(a[0],a[1]),(b[0],b[1]); t=fa!=fb
        if (v,u,t) in C: C[v,u,t].append((-sh[0]*(-1 if t else 1),-sh[1]))
        else: C.setdefault((u,v,t),[]).append(sh)
    def all_(Q):
        for L in Q:
            K=[q for i,q in enumerate(L) if q[1]>=3 or i==len(L)-1]
            for x,y in zip(L[:-1],L[1:]): add(x,y)
            for x,y in zip(K[:-1],K[1:]): add(x,y)
    all_(seqs()); now=dict(C); C.clear(); all_(seqs(True)) # what was measured first may have had some of them in other places
    for (u,v,t),S in now.items(): C.pop((v,u,t),None); C[u,v,t]=S
    return C
def skin(q): r,g,b=[q[...,k].astype(int) for k in range(3)]; return float(((q[...,3]>127)&(r>150)&(r-b>50)&(g>80)&(g<200)&(r-g>25)&(r-g<110)&(b>60)).sum())
def drawing(c,k):
    "drawing k of a clip as it is in the game"
    z=np.load(OUT+c+'.npz')['new']; n=int(np.nonzero(z==k)[0][0]); y=np.load(D_+'out/act_%s.npz'%c); return y['D'][n],y['J'][n],y['box']
def oldnum(c,k):
    z=np.load(OUT+c+'.npz'); new=z['new']; return next((int(n) for n in z['need'] if new[n]==k),None)
_whole=collections.OrderedDict()
def whole(c):
    "a film with all that is in the game of it: drawings, joints, box, their numbers in the game, when they come (48 is a second), and small ones to compare"
    if c in _whole: _whole.move_to_end(c); return _whole[c]
    import natural
    y=np.load(D_+'out/act_%s.npz'%c); new=np.load(OUT+c+'.npz')['new']; D=y['D']; n=min(len(D),len(new)); I=[i for i in range(n) if new[i]>=0]
    try: pos=np.float32(natural.steps(c)[0])
    except Exception: pos=np.arange(len(D))*4.
    b=[int(v) for v in y['box']]; S={i:cv2.resize(D[i].astype(np.float32)*np.dstack([D[i][...,3:]/255.]*4),None,fx=.125,fy=.125,interpolation=cv2.INTER_AREA) for i in I}
    _whole[c]=dict(D=D,J=y['J'],b=b,new=new,I=I,pos=pos,S=S)
    while len(_whole)>2: _whole.popitem(last=False)
    return _whole[c]
def other(B,Jb,bb):
    "mirrored"
    Jb=Jb.copy(); Jb[:,0]*=-1; return B[:,::-1],swap(Jb),(-(bb[0]+B.shape[1]),bb[1],-bb[0],bb[3])
def lay(A,ba,B,bb):
    "both on one sheet"
    x0,y0=min(ba[0],bb[0]),min(ba[1],bb[1]); x1,y1=max(ba[0]+A.shape[1],bb[0]+B.shape[1]),max(ba[1]+A.shape[0],bb[1]+B.shape[0]); Q=[]
    for q,b in ((A,ba),(B,bb)): c=np.zeros((y1-y0,x1-x0,4),np.uint8); c[b[1]-y0:b[1]-y0+q.shape[0],b[0]-x0:b[0]-x0+q.shape[1]]=q; Q.append(c)
    return Q,(x0,y0,x1,y1)
FEET=[29,30,31,32]
HAND={('brink_slant44.2','brink_slant44.1'):(12,38),('brink_slant44.1','brink_slant56.1'):(46,0),('low_side27.1','low_slant27.1'):(36,58),('low_slant28.1','low_slant28.0'):(74,56),('low_slant43.2','low_side9.1'):(32,8),('low_slant54.1','low_slant23.0'):(26,30)} # found by looking at them: drawings of the one film and of the other
HAND_T={('brink_slant56.1','brink_slant44.2'):(27,4)} # the second one in a mirror
MOVED={('low_side54.0','low_side9.1'),('low_slant27.1','low_side27.1')} # films that lie elsewhere on their sheets: he is where he was, only the numbers differ
def places(X,i,Y,j,t,dx,dy):
    "drawing i of the one and j of the other as they lie in the game, and by how much the second one is moved"
    A,Ja,ba=X['D'][i],X['J'][i],X['b']; B,Jb,bb=Y['D'][j],Y['J'][j],Y['b']
    if t: B,Jb,bb=other(B,Jb,bb)
    if np.abs(Ja[FEET,:2]-Jb[FEET,:2]).max()<14 and abs(dx)<20 and abs(dy)<20: dx=dy=0. # both feet where they were: nothing has moved
    x,y=int(round(dx*1.10)),int(round(dy*1.15)); return A,Ja,ba,B,Jb,(bb[0]+x,bb[1]+y,bb[2],bb[3]),dx,dy
def nearest(X,u,Y,v,t,dx,dy,most=150.):
    "from where to where it is best: hardly any difference, and not far from what is wanted"
    ha,wa=next(iter(X['S'].values())).shape[:2]; hb,wb=next(iter(Y['S'].values())).shape[:2]; ox=dx*1.10/8; oy=dy*1.15/8; ba=X['b']; bb=Y['b']; bx=(-(bb[0]+Y['D'].shape[2]) if t else bb[0]); ax,ay=ba[0]/8,ba[1]/8; cx,cy=bx/8+ox,bb[1]/8+oy
    x0,y0=int(np.floor(min(ax,cx))),int(np.floor(min(ay,cy))); W=int(np.ceil(max(ax+wa,cx+wb)))-x0+1; H=int(np.ceil(max(ay+ha,cy+hb)))-y0+1
    def put(S,x,y,flip):
        o=np.zeros((len(S),H,W,4),np.float32); xi,yi=int(round(x))-x0,int(round(y))-y0
        for k,q in enumerate(S): q=q[:,::-1] if flip else q; o[k,yi:yi+q.shape[0],xi:xi+q.shape[1]]=q[:H-yi,:W-xi]
        return o
    I=[i for i in X['I'] if abs(X['pos'][i]-X['pos'][u])<=most]; J=[j for j in Y['I'] if abs(Y['pos'][j]-Y['pos'][v])<=most]
    A=put([X['S'][i] for i in I],ax,ay,False); B=put([Y['S'][j] for j in J],cx,cy,t); area=max(1.,float((A[0][...,3]>127).sum())); R=[]
    for a,i in enumerate(I):
        d=np.abs(B-A[a]).sum(3); d=cv2_sum(d)/area
        for b_,j in enumerate(J):
            Ja=X['J'][i][FEET,:2]; Jb=Y['J'][j]; Jb=other(Y['D'][j][:1],Jb,Y['b'])[1] if t else Jb; far=float(np.abs(Ja-Jb[FEET,:2]-np.float32((dx*1.10,dy*1.15))).max()) if abs(dx)>20 or abs(dy)>20 else float(np.abs(Ja-Jb[FEET,:2]).max()); way=abs(X['pos'][i]-X['pos'][u])+abs(Y['pos'][j]-Y['pos'][v]); R.append((way+.55*float(d[b_])+.5*max(0.,far-10.),i,j,float(d[b_]),way))
    return sorted(R)
def cv2_sum(d): return d.reshape(len(d),-1).sum(1)
def long_(Ja,Jb,dx,dy):
    "how many drawings lie between: hands, body and feet go no faster than they would"
    d=np.hypot(Ja[:33,0]-Jb[:33,0]-dx,Ja[:33,1]-Jb[:33,1]-dy); return int(np.clip(round(max(max(d[15],d[16])/6.,max(d[k] for k in (0,11,12,23,24))/4.,max(d[k] for k in (25,26,29,30,31,32))/4.5)),5,20))
def make():
    from clean import marks,judge
    C=pairs(); print(len(C),'pairs',flush=True); R=[]; t0=time.time(); had=set()
    OLD={k for k,v in pickle.load(open(D_+'match/bridge_known.pkl.before','rb')).items() if v is None} if os.path.exists(D_+'match/bridge_known.pkl.before') else set() # nothing close to each other there, as was found before
    f_=D_+'match/bridge_known.pkl'; KNOWN=pickle.load(open(f_,'rb')) if os.path.exists(f_) else {} # by the numbers of the films: (clip, number, clip, number, turned) -> where it is best, None: nowhere
    for (u,v,t),S in sorted(C.items()):
        person=next((p for p in SHORT if u[0].startswith(SHORT[p]+'_')),None)
        if person is None: continue
        X,Y=whole(u[0]),whole(v[0]); at=lambda Z,k:next((i for i in Z['I'] if Z['new'][i]==k),min(Z['I'],key=lambda i:abs(int(Z['new'][i])-k))); iu,jv=at(X,u[1]),at(Y,v[1]); sx,sy=[float(q) for q in np.median(np.array(S),0)]
        if max(abs(sx),abs(sy))>=(600 if (u[0],v[0]) in HAND else 170) and (u[0],v[0]) not in MOVED and (v[0],u[0]) not in MOVED: print('too far apart',u,v,sx,sy); continue
        if max(abs(sx),abs(sy))>=900: print('much too far apart',u,v,sx,sy); continue
        kn=(u[0],iu,v[0],jv,t); tried=[]; got=None
        by_hand=(HAND_T if t else HAND).get((u[0],v[0]))
        if by_hand:
            n_=lambda c,q:int(np.load(OUT+c+'.npz')['new'][q]); by_hand=by_hand if isinstance(by_hand,tuple) else min(by_hand,key=lambda q:abs(at(X,n_(u[0],q[0]))-iu)+abs(at(Y,n_(v[0],q[1]))-jv)) # several: the one that is nearest
            by_hand=(at(X,n_(u[0],by_hand[0])),at(Y,n_(v[0],by_hand[1]))); KNOWN[kn]=by_hand
        if kn in KNOWN and KNOWN[kn] is None: print('%s %d -> %s %d%s nothing whole, known'%(u+v+('T' if t else '',))); continue
        for far_,none_ in ((70,1.),(150,.45))[kn in OLD:]: # first those that are close to each other; if there are none, wider ways, but only if they are quite clean
            L=[(0.,)+KNOWN[kn]+(0.,abs(X['pos'][KNOWN[kn][0]]-X['pos'][iu])+abs(Y['pos'][KNOWN[kn][1]]-Y['pos'][jv]))] if kn in KNOWN else nearest(X,iu,Y,jv,t,sx,sy)
            tried=[]
            for cost,i,j,d,way in L:
                if any(abs(int(X['new'][i])-int(X['new'][a]))+abs(int(Y['new'][j])-int(Y['new'][b]))<5+2*len(tried) for a,b in tried): continue
                tried.append((i,j))
                if len(tried)>(10 if far_<100 else 5): break
                A,Ja,ba,B,Jb,bb,dx,dy=places(X,i,Y,j,t,sx,sy); Q,_=lay(A,ba,B,bb); m=moved(*Q)
                y_,x_=np.nonzero(np.maximum(Q[0][...,3],Q[1][...,3])>8); Q=[q[max(0,y_.min()-6):y_.max()+7,max(0,x_.min()-6):x_.max()+7].copy() for q in Q] # no more than there is to be seen
                if m>far_ and not by_hand: continue
                less=1; between=list(mid.between([(Q[0],Q[1],f) for f in (.17,.33,.5,.67,.83)],2)); M=[marks(q) for q in [Q[0]]+between+[Q[1]]]; bad=float(judge(M,[0,6]).max())
                if by_hand or far_>100:
                    for l_ in (2,4):
                        other_=list(mid.between([(Q[0],Q[1],f) for f in (.17,.33,.5,.67,.83)],2,l_)); b_=float(judge([marks(q) for q in [Q[0]]+other_+[Q[1]]],[0,6]).max())
                        if b_<bad: less,between,bad=l_,other_,b_
                if bad<=(2. if by_hand else none_): got=(i,j,d,way,bad,m,dx,dy,[Q[0]]+between+[Q[1]]); got_less=less; break
            if got: break
        what='%-18s %3d -> %-18s %3d%s'%(u+v+('T' if t else ' ',))
        KNOWN[kn]=got[:2] if got else None
        pickle.dump(KNOWN,open(f_,'wb'))
        if not got: print(what,'nothing whole, tried',len(tried),[(int(X['new'][i]),int(Y['new'][j])) for i,j in tried],flush=True); continue
        i,j,d,way,bad,m,dx,dy,Q=got; key=((u[0],int(X['new'][i])),(v[0],int(Y['new'][j])),t); print(what,'by',key[0][1],key[1][1],'differs %.0f way %.0f moved %.0f torn %.1f shift %.0f %.0f'%(d,way,m,bad,dx,dy),'again' if key in had else '',flush=True)
        if key in had: continue
        had.add(key); prev=np.hstack([cv2.resize(np.where(q[...,3:]>0,q[...,:3]*(q[...,3:]/255.)+90*(1-q[...,3:]/255.),90).astype(np.uint8),None,fx=.22,fy=.22,interpolation=cv2.INTER_AREA) for q in Q])[...,::-1]; prev=np.ascontiguousarray(prev); cv2.putText(prev,'%s%d>%s%d%s %.0f %.1f'%(u[0].split('_')[1],key[0][1],v[0].split('_')[1],key[1][1],'T' if t else '',way,bad),(2,9),0,.33,(255,255,255),1)
        R.append(dict(key=key,good=True,shift=(float(dx),float(dy)),turn=t,prev=prev,n=long_(Ja,Jb,dx,dy),less=got_less,person=person,old=(X['b'],i,j)))
    pickle.dump(KNOWN,open(f_,'wb'))
    pickle.dump(R,open(D_+'match/bridges.pkl','wb')); print(len(R),'bridges for',len(C),'%d s'%(time.time()-t0))
def name(q): return '%s_%s_br%s'%(SHORT[q['person']],sight_of(q['key'][0][0]),'%s.%d-%s.%d%s'%(q['key'][0][0].split('_',1)[1],q['key'][0][1],q['key'][1][0].split('_',1)[1],q['key'][1][1],'t' if q['turn'] else ''))
def encode():
    "the good ones as they are to be in the game"
    R=pickle.load(open(D_+'match/bridges.pkl','rb')); t0=time.time(); all_=0; k=0
    for q in R:
        if not q['good']: continue
        f=AV+'act.%s'%name(q)
        if os.path.exists(f+'.ivf') and os.path.exists(f+'.npz') and np.load(f+'.npz')['n']==q['n']: continue
        (u,v,t),(dx,dy)=q['key'],q['shift']; A,Ja,ba=drawing(*u); B,Jb,bb=drawing(*v)
        if t: B=B[:,::-1]; Jb=Jb.copy(); Jb[:,0]*=-1; Jb=swap(Jb); bb=(-(bb[0]+B.shape[1]),bb[1],-bb[0],bb[3])
        X,Y=int(round(dx*1.10)),int(round(dy*1.15)); bb=(bb[0]+X,bb[1]+Y); x0,y0=min(ba[0],bb[0]),min(ba[1],bb[1]); x1,y1=max(ba[0]+A.shape[1],bb[0]+B.shape[1]),max(ba[1]+A.shape[0],bb[1]+B.shape[0]); Q=[]
        for w,b in ((A,ba),(B,bb)): c=np.zeros((y1-y0,x1-x0,4),np.uint8); c[b[1]-y0:b[1]-y0+w.shape[0],b[0]-x0:b[0]-x0+w.shape[1]]=w; Q.append(c)
        n=q['n']; U=[(i+1)/(n+1) for i in range(n)]; y_,x_=np.nonzero(np.maximum(Q[0][...,3],Q[1][...,3])>8); c_=(slice(max(0,y_.min()-6),y_.max()+7),slice(max(0,x_.min()-6),x_.max()+7)); D=[Q[0]]+[np.zeros_like(Q[0]) for _ in U]+[Q[1]]
        for o_,r_ in zip(D[1:-1],mid.between([(Q[0][c_].copy(),Q[1][c_].copy(),float(w)) for w in U],2,q.get('less',1))): o_[c_]=r_
        D=np.stack(D); Jb=Jb.copy(); Jb[:,0]+=dx; Jb[:,1]+=dy; J=np.stack([Ja*(1-w)+Jb*w for w in [0]+U+[1]]).astype(np.float32); sg=sight_of(u[0]); box=np.int32((x0,y0,x1,y1)); fc=dict(M=np.zeros((0,2,3),np.float32),cc=np.zeros(0))
        if sg in ('front','slant','side'): r,rj=ref_of(q['person'],sg); M,cc=mouths.track(D,J,box,r,rj); fc=dict(M=M,cc=cc)
        s=pack(name(q),D,J,box,np.zeros(len(D),int),False,fc); z=dict(np.load(f+'.npz')); z.update(at=4.,n=n); np.savez(f+'.npz',**z); all_+=s; k+=1; print(name(q),len(D),'%.2f MB'%(s/1e6),flush=True)
    print(k,'made, %.1f MB, %d s'%(all_/1e6,time.time()-t0))
def ready():
    R=pickle.load(open(D_+'match/bridges.pkl','rb')) if os.path.exists(D_+'match/bridges.pkl') else []; return [(q,name(q)) for q in R if q['good'] and os.path.exists(AV+'act.%s.ivf'%name(q))]
def swap(J):
    "left and right change places"
    J=J.copy()
    for a in range(1,33,2):
        if a>=11 or a in (1,): J[[a,a+1]]=J[[a+1,a]]
    return J
def sheet(out,which=None):
    R=[q for q in pickle.load(open(D_+'match/bridges.pkl','rb')) if which is None or q['good']==which]; W=2100; rows=[];row=[];w=0
    for q in R:
        p=q['prev']
        if w+p.shape[1]>W and row: rows.append(row); row=[];w=0
        row.append(p); w+=p.shape[1]+6
    rows.append(row); L=[]
    for r in rows: h=max(p.shape[0] for p in r); L.append(np.pad(np.hstack([np.pad(p,((0,h+4-p.shape[0]),(0,6),(0,0))) for p in r])[:,:W],((0,0),(0,max(0,W-sum(p.shape[1]+6 for p in r))),(0,0))))
    cv2.imwrite(out,np.vstack(L),[1,86]); print(out,len(R),np.vstack(L).shape)
if __name__=='__main__':
    if sys.argv[1]=='make': make()
    if sys.argv[1]=='encode': encode()
    if sys.argv[1]=='sheet': sheet(sys.argv[2],{'good':True,'bad':False}.get(sys.argv[3]) if len(sys.argv)>3 else None)
