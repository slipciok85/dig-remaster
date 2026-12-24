# Which painted pose stands for every picture of all the other costumes. -> auto.pkl {costume:{i:[(who,k,m,x,y,score),...]}}
import os
from troupe import *
from concurrent.futures import ProcessPoolExecutor
with contextlib.redirect_stdout(io.StringIO()):
    os.chdir('/home/claude/work/heads'); from frames import person,IL,BW,BH; os.chdir(here)
cv2.setNumThreads(1); CL=['skin','navy','orange','boot','light','hair']; KG={'low':['skin','navy','orange','boot','grey','hair'],'brink':['skin','navy','orange','boot','grey','hair'],'mag':['skin','boot','orange','boot','white','hair']}
F,WALK,N0=pickle.load(open('f2.pkl','rb'))
own=set()
for c in (14,16,18):
    for f in F[c]: own|=set(np.unique(f[3][f[4]]).tolist())
IDX=np.array(sorted(own)); FOLK=np.zeros(256,bool); FOLK[IDX]=True; FOLK[192:239]=True
HOLE={102,104,114,158,172,231,232,261,308,313,190,214}
def chan(who,rgb,A): # class maps of a small picture in the colours of the game
    K=KEYS[who]; names=[n for n in dict.fromkeys(KG[who])]; d=((lab(rgb)[:,None]-lab([K[n][1] for n in names])[None])**2*np.float32([1,1,1])).sum(2).argmin(1).reshape(A.shape); o=np.zeros(A.shape+(6,),np.float32)
    for j,n in enumerate(KG[who]):
        if j!=KG[who].index(n): continue
        o[...,j]=(d==names.index(n))*A
    return o
def small(q): h,w=q.shape[:2]; s=cv2.resize(q.astype(np.float32),(max(1,round(w/4)),max(1,round(h/4))),interpolation=cv2.INTER_AREA); A=s[...,3]/255; return np.where(A[...,None]>.1,s[...,:3]/np.maximum(A[...,None],.1),0),A
POSES={}
WT=np.float32([1.7,1,1,1,1,1.2])
def scaled(q,z): return q if z==1 else np.clip(cv2.resize(q.astype(np.float32),None,fx=z,fy=z,interpolation=cv2.INTER_AREA),0,255).round().astype(np.uint8)
def poses(who,z=1):
    if (who,z) not in POSES:
        o=[]
        for k in range(10*len(PP[who][0])):
            for m in(False,True):
                rgb,A=small(scaled(sprite(who,k,m)[0],z)); c=cv2.GaussianBlur(chan(who,rgb,(A>.5).astype(np.float32)),(0,0),.9)*WT; ys,xs=np.where(A>.5); hx=xs[ys<ys.min()+9*z]; o.append((k,m,c,(np.median(hx),ys.min())))
        POSES[who,z]=o
    return POSES[who,z]
STEPS={0,1,2,3,11,12,13,14,16,17,18,30,31,32,33,34,40,41,42,43,44,45,46,47,48,49}
OLD={'low':{90,91,92,93,94,95,96,97,98,99},'brink':{80,81,82},'mag':set()} # with the torch in the hand
SHOVEL={'low':set(range(110,120)),'brink':set(range(110,117)),'mag':set()}
def banned(who,f): # nobody walks on the spot, and a raised arm has to be there
    c,an=f[0],f[8]; o=set(OLD[who])|SHOVEL[who]; g=DG[who]
    if c in(14,15,16,17,18,19) and an>=0 and (an%1000<=20 or an%1000>=44): o|=STEPS|{g+1,g+2,g+3,g+6,g+7,g+8}|set(range(g+20,g+30))|({35,36,37,38,39} if who=='low' else set())
    if c in(14,15,16,17,18,19) and an>=4000: o|={0,1,2,3,30,31,32,33,34,40,41,42,43,44,45,46,47,48,49} # neither from the side nor quite from the front
    if c in(14,15,16,17,18) and an>=0: # what can be meant is known here
        n_=an%1000; G=g+10; still={4,10,15,g,g+5}; go=set(range(g+20,g+30))|{0,1,2,3,4,10,11,15,16,30,31,32,33,34,40,41,42,43,44,45,46,47,48,49,g,g+1,g+2,g+3,g+5,g+6,g+7,g+8}
        may=go if n_==2 or 21<=n_<=43 else still if n_ in(0,1,3,4,5) else still|{G} if n_ in(6,7,8,9) else still|{g+4,g+9,G+4,G+5,G+9}|({56,58,59} if who=='low' else set()) if n_==10 else still|{20,21,22,23}|({53,54,55} if who=='low' else {38,39}) if n_==11 else still|({50,51,52} if who=='low' else {35,36,37}) if n_==12 else None
        if may: o|=set(range(100))-may
        if n_ in(0,1,3,4,5,10,11,12) or (who=='mag' and n_ in(6,7,8,9)): o|=set() if an>=4000 else {0:{4,10,g+5,g+9,10+g},1:{10,15,g},2:{4,15,g,g+4},3:{10,15,g}}[an//1000%4] # which way he looks
    if c not in TWO and c!=58 and not(c in(14,15,16,17,18) and an>=0 and 21<=an%1000<=43) and len({person(h[0]) for h in f[5]})<=1: # how far he is turned: the width of the chest
        q=f[4]&FOLK[f[3]]; yy=np.where(q.any(1))[0]; z=ZOOM.get(c,1)
        if len(yy) and yy.max()+1-yy.min()>55*z:
            a=yy.min(); h=yy.max()+1-a; w=[np.ptp(np.where(t)[0])+1 for t in q[a+int(h*.24):a+int(h*.36)] if t.any()]; w=float(np.median(w))/z if w else 0; side={0,1,2,3,4,30,31,32,33,34}|({35,36,37,38,39} if who=='low' else set()); flat={10,11,15,16}|set(range(40,50))
            if w<15.8: o|=flat|set(range(g,g+10))
            elif w<21.6: o|=flat|side
            else: o|=side
    m=np.where(f[4],CL_[f[3]],0); ys=np.where((m==5)|(m==8)|((m==2)&(who=='mag')))[0]; sk=np.where(m==1)[0]
    if not(len(ys) and len(sk) and sk.min()<ys.min()-4): o|={50,51,52} if who=='low' else {35,36,37}
    return o
_T=np.float32([[225,135,100],[27,27,58],[190,78,8],[8,8,18],[85,50,28],[125,125,135],[245,245,245],[225,185,85],[150,60,10]]); CL_=np.uint8([1,2,3,4,5,6,7,8,3])[((lab(np.clip(PL,0,255))[:,None]-lab(_T)[None])**2).sum(2).argmin(1)]
def match(who,C,head,back,z=1,bottom=None,ban=()): # C class maps with a border, head: middle and top there
    C=C*WT; H,W=C.shape[:2]; todo=[(k,m,c,(hx,hy),0) for k,m,c,(hx,hy) in poses(who,z) if k not in ban and k not in SHOVEL[who]]; C2=half(C)
    if head is not None and bottom is not None: # only as much of him as is seen above the edge of a hole
        for k,m,c,(hx,hy) in poses(who,z):
            e=int(hy+bottom-head[1]+1)
            if k in ban or k in SHOVEL[who]: continue
            if 12<e<c.shape[0]-5: todo.append((k,m,c[:e],(hx,hy),e))
    if not todo: return match(who,C/WT,head,back,z,bottom)
    def run(C,c,k,hx,hy,e,s):
        h,w=c.shape[:2]
        if h>C.shape[0] or w>C.shape[1]: return -9,0,0
        r=sum(cv2.matchTemplate(C[...,j],c[...,j],cv2.TM_CCORR) for j in range(6))/2
        if head is not None:
            yy,xx=np.mgrid[0:r.shape[0],0:r.shape[1]]; r=r-(np.maximum(0,np.abs(xx*s+hx-head[0])-3*s)**2+np.maximum(0,np.abs(yy*s+hy-head[1])-3*s)**2)*(6 if k not in(24,26,27) else 1.2)/s/s
        _,v,_,(x,y)=cv2.minMaxLoc(r.astype(np.float32)); return 2*v/((c**2).sum()+(C**2).sum())-(.012 if e else 0),x,y
    first=[]
    for t in todo:
        k,m,c,(hx,hy),e=t; key=id(c) if not e else None; c2=HALF.get(key) if key else None
        if c2 is None:
            c2=half(c)
            if key: HALF[key]=c2
        first.append((run(C2,c2,k,hx,hy,e,2)[0],len(first)))
    first.sort(reverse=True); best=[]
    for _,i in first[:14]: k,m,c,(hx,hy),e=todo[i]; v,x,y=run(C,c,k,hx,hy,e,1); best.append((v-(.02 if k in STEPX[who] else 0),k,m,x,y,e))
    best=[b for b in best if b[0]>-5]
    if not best and len(ban): return match(who,C/WT,head,back,z,bottom)
    best.sort(reverse=True); return best
HALF={}
STEPX={'low':set(range(4))|{11,12,13,14,16,17,18}|set(range(30,50))|{61,62,63,66,67,68}|set(range(80,90)),'brink':set(range(4))|{11,12,13,14,16,17,18}|set(range(30,35))|set(range(40,50))|{51,52,53,56,57,58}|set(range(70,80))|set(range(100,110)),'mag':set(range(4))|{11,12,13,14,16,17,18}|set(range(30,35))|set(range(40,50))|{51,52,53,56,57,58}|set(range(70,90))}
def half(c): h,w=c.shape[0]//2*2,c.shape[1]//2*2; c=c[:h,:w]; return ((c[::2,::2]+c[1::2,::2]+c[::2,1::2]+c[1::2,1::2])/4).astype(np.float32)
def one(a):
    c,i=a; f=F[c][i]; px,on,H_=f[3],f[4],f[5]; folk=on&FOLK[px]; B=40; out=[]
    if folk.sum()<60: return c,i,[]
    pp=[]
    for h in H_:
        w=person(h[0])
        if w in('low','mag','brink') and w not in[p[0] for p in pp]:
            lo=np.asarray(IL[h[0]][1]).reshape(BH,BW); lo=lo if h[3]>0 else lo[:,::-1]; X=(h[1] if h[3]>0 else h[1]-BW+1)-f[1]; Y=h[2]-f[2]; ys,xs=np.where((lo>0)&(lo<255)); look=IL[h[0]][2] if len(IL[h[0]])>2 else None; pp.append((w,(X+np.median(xs)+B,Y+ys.min()+B),look))
    rgb=PL[px]; A=np.pad(folk.astype(np.float32),B); R=np.pad(rgb,((B,B),(B,B),(0,0)))
    z=ZOOM.get(c,1); by=np.where(folk.any(1))[0].max()+B if c in HOLE else None
    if not pp: # nobody's face is seen
        for w in CAST.get(c,('low','mag','brink')): C=cv2.GaussianBlur(chan(w,R,A),(0,0),.9); pp.append((w,None,None,match(w,C,None,None,z,None,banned(w,f))[0]))
        w=max(pp,key=lambda p:p[3][0]); s,k,m,x,y,e=w[3]; return c,i,[(w[0],k,m,x-B+f[1]-500,y-B+f[2]-340,s,z,e)]
    left=A.copy()
    def put(w,b):
        s,k,m,x,y,e=b; out.append((w,k,m,x-B+f[1]-500,y-B+f[2]-340,s,z,e)); q=small(scaled(sprite(w,k,m)[0],z))[1]>.5; q=q[:e] if e else q; h,ww=q.shape; t=left[y:y+h,x:x+ww]; t[cv2.dilate(q.astype(np.uint8),np.ones((5,5)))[:t.shape[0],:t.shape[1]]>0]=0
    for w,hd,look in pp: C=cv2.GaussianBlur(chan(w,R,left if len(pp)>1 else A),(0,0),.9); put(w,match(w,C,hd,None,z,by,banned(w,f))[0])
    if c in TWO: # somebody whose head is not on the list
        for _ in range(2):
            n_,l_,st_,_c=cv2.connectedComponentsWithStats(left.astype(np.uint8),connectivity=8)
            if n_<2: break
            j=1+st_[1:,4].argmax()
            if st_[j,4]<260*z*z: break
            b=[]
            for w in CAST[c] if len(CAST[c])>1 else('low','mag','brink'):
                if w in[o[0] for o in out]: continue
                C=cv2.GaussianBlur(chan(w,R,(l_==j).astype(np.float32)),(0,0),.9); b.append((w,match(w,C,None,None,z)[0]))
            if not b: break
            w,m_=max(b,key=lambda t:t[1][0])
            if m_[0]*2<.30: break
            put(w,m_)
    return c,i,out
CAST={}
def cast(c):
    n={}
    for f in F[c]:
        for w in {person(h[0]) for h in f[5]}&{'low','mag','brink'}: n[w]=n.get(w,0)+1
    return tuple(w for w in n if n[w]>.12*max(n.values())) or('low','mag','brink')
TWO={33,53,262,60,73,137,164,174,189,190,199,197,229,213}
ZOOM={}
def tall(c): # heights of all who stand upright, boots and all
    H=[]
    for f in F[c]:
        k=CL_[f[3]]; m=(f[4]&(FOLK[f[3]]|(k==4))).astype(np.uint8); n_,l_,st_,_c=cv2.connectedComponentsWithStats(cv2.dilate(m,np.ones((5,1),np.uint8)),connectivity=8)
        for j in range(1,n_):
            l_[m==0]=0; yy=np.where((l_==j).any(1))[0]; t=(st_[j,0],yy.min(),st_[j,2],np.ptp(yy)+1,((l_==j)).sum()) if len(yy) else (0,0,9,1,0)
            if t[4]>350 and t[3]>1.9*t[2]:
                on=l_==j; hr=np.where(on&((k==5)|(k==8)|((k==2)|(k==4)))&(np.arange(on.shape[0])[:,None]<t[1]+16))[0]
                if len(hr): H.append(t[1]+t[3]-hr.min())
    return H
def size(c): # the game drew some of them smaller
    H=tall(c)
    if len(H)<2 or c in HOLE and c not in(158,172,190): return c,1
    h=np.percentile(H,75)/63; return c,1 if h>.93 else float(np.clip(round(h/.05)*.05,.5,1))
if __name__=='__main__':
    todo=[(c,i) for c in sorted(F) if c not in(1,2,3,8,22,23,127) for i in range(len(F[c])) if (c,i) not in WALK and (c not in(14,16,18) or i>=N0[c])]; R={}
    for w in KEYS: [poses(w,z) for z in(1,)]
    ZOOM.update(dict(map(size,sorted({c for c,_ in todo}))))
    ZOOM[77]=.5; CAST.update({c:cast(c) for c in F}); CAST.update({197:('low','mag'),229:('low','brink'),20:('low',),105:('low',),222:('low',),223:('brink',),213:('low','brink','mag')})
    print({c:z for c,z in ZOOM.items() if z!=1},flush=True)
    key=lambda c,i:(c,round(ZOOM.get(c,1),2),hash(F[c][i][3].tobytes()+F[c][i][4].tobytes()),F[c][i][1],F[c][i][2]); KEEP=pickle.load(open('autocache.pkl','rb')) if os.path.exists('autocache.pkl') else {}; new=[t for t in todo if key(*t) not in KEEP or any(p[1] in banned(p[0],F[t[0]][t[1]]) for p in KEEP[key(*t)])]; print(len(todo),'to do',len(new),flush=True)
    with ProcessPoolExecutor(2) as ex:
        for n,(c,i,o) in enumerate(ex.map(one,new,chunksize=8)):
            KEEP[key(c,i)]=o
            if n%400==399: print(n+1,flush=True)
    pickle.dump(KEEP,open('autocache.pkl','wb'))
    for c,i in todo: R.setdefault(c,{})[i]=KEEP[key(c,i)]
    pickle.dump((R,FOLK),open('auto.pkl','wb')); print(len(todo),'pictures; without anybody',sum(not o for r in R.values() for o in r.values())); print({c:round(float(np.mean([p[5] for o in r.values() for p in o] or [0])),2) for c,r in R.items()})
