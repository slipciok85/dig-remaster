# Which of the new drawings looks most like each old picture of the five walking costumes. -> remap.pkl {(costume, picture): (who, drawing, mirrored, score)}
import sys; sys.argv=['x','/dev/null']
from auto import *
import pickle
F2,WALK2,n0=pickle.load(open('f2.pkl','rb'))
TONES=np.float32([[225,135,100],[27,27,58],[190,78,8],[8,8,18],[85,50,28],[125,125,135],[245,245,245],[225,185,85],[150,60,10]]); TONE_=np.uint8([1,2,3,4,5,6,7,8,3])
L_=lab(TONES); CLASS=TONE_[((lab(np.clip(PL,0,255))[:,None]-L_[None])**2).sum(2).argmin(1)]
def blond(c): l=lab(c); return (l[:,2]>24)&(l[:,1]<21)&(l[:,0]>35)
CB=CLASS.copy(); CB[blond(np.clip(PL,0,255))]=8
def rng(s): return [i for q in s.split(',') for a,b in [q.split('-') if '-' in q else (q,q)] for i in range(int(a),int(b)+1)]
FACE_={'low':dict(L='0-4,20-23,25-27,30-39,55',LF='5-9,12-14,29,50,56,57,65-79,85-89',F='10,11,40-44,52,53,58',B='15,16,45-49,51,54,59',RB='17,18,60-64,80-84'),
'brink':dict(L='0-4,20-24,30-34,84,98,100-109',LF='5-9,12-14,25,35,55-69,75-79',F='10,11,37,38,40-44,96',B='15,16,28,29,36,39,45-49,99',RB='17-19,50-54,70-74',R='97'),
'mag':dict(L='0-4,20-23,30-34,80-89',LF='5-9,12-14,24-26,35,55-69,75-79',F='10,11,37,38,40-44',B='15,16,28,29,36,39,45-49',RB='17-19,50-54,70-74')}
MIR=dict(L='R',LF='RF',F='F',B='B',RB='LB',R='L')
STEP={'low':set(rng('0-3,11-14,16-18,30-49,61-63,66-68,80-89')),'brink':set(rng('0-3,11-14,16-18,30-34,40-49,51-53,56-58,70-79,100-109')),'mag':set(rng('0-3,11-14,16-18,30-34,40-49,51-53,56-58,70-89'))}
STAND={'low':{4,5,10,15,19,60,65},'brink':{4,5,10,15,19,50,55,104},'mag':{4,5,10,15,19,50,55}}; IDLE={'low':{5,6,8,10,15,4,58,59,60,65,70,72},'brink':{4,5,10,15,50,55,60,62},'mag':{4,5,10,15,50,55,9,29,60,62}}
W_,H_=60,88; W8={1:2.2,2:1,3:1,4:1.2,5:1.8,6:1,7:2.0,8:1.8}
def feat(t): # t: map of colours, feet at the lower edge
    out=[]
    for c,w in W8.items():
        m=(t==c).astype(np.float32); m=cv2.GaussianBlur(m,(0,0),1.1); out.append(cv2.resize(m,(W_//2,H_//2),interpolation=cv2.INTER_AREA)*w)
    v=np.concatenate([o.ravel() for o in out]); return v
def canvas(t,dx=0,dy=0): # hips in the middle
    ys,xs=np.where(t>0); b=ys.max()+1; h=b-ys.min(); s=np.isin(t[int(ys.min()+h*.5):int(ys.min()+h*.8)],(3,9)); hx=np.where(s)[1]; cx=np.median(hx) if len(hx) else np.median(xs); o=np.zeros((H_,W_),np.uint8); X=int(round(W_/2-cx))+dx; Y=H_-2-b+dy
    for y in range(max(0,-Y),min(t.shape[0],H_-Y)):
        x0,x1=max(0,-X),min(t.shape[1],W_-X)
        if x1>x0: o[y+Y,x0+X:x1+X]=t[y,x0:x1]
    return o
HAIR={'low':(5,6),'brink':(8,5),'mag':(4,5,2)}
def norm(v): return v/max(np.linalg.norm(v),1e-6)
def headpatch(t,who): # the head by itself: skin, hair, the rest
    n,l,st,ce=cv2.connectedComponentsWithStats(np.isin(t,HAIR[who]).astype(np.uint8),connectivity=8); ys=np.where((t>0).any(1))[0]; y0,y1=ys.min(),ys.max()+1; best=None
    for j in range(1,n):
        x,y,w,h,ar=st[j]
        if ar<8 or w>24 or y>y0+(y1-y0)*.6: continue
        sc=ar-1.5*(y-y0)*(.5 if who=='mag' else 1)
        if best is None or sc>best[0]: best=(sc,j)
    if best is None: return [np.zeros(1,np.float32)]*9
    x,y,w,h,ar=st[best[1]]; near=np.zeros_like(t); 
    yy,xx=np.mgrid[0:t.shape[0],0:t.shape[1]]; box=(yy>=y-1)&(yy<y+13)&(xx>=x-7)&(xx<x+w+7); m=box&np.isin(t,(1,)+HAIR[who]); cx=int(round(np.median(np.where(m)[1]))) if m.any() else x+w//2; out=[]
    P=np.pad(t,12)
    for dx in(-1,0,1):
        for dy in(-1,0,1):
            p=P[y+12+dy:y+12+dy+13,cx+12+dx-9:cx+12+dx+10]; ch=[(p==1)*1.2,np.isin(p,HAIR[who])*1.0]; out.append(norm(np.concatenate([cv2.GaussianBlur(c.astype(np.float32),(0,0),.8).ravel() for c in ch])))
    return out
def parts(t): # body without the head: arms and chest, and legs
    o=[]
    for c,w in W8.items():
        m=(t==c).astype(np.float32); m=cv2.GaussianBlur(m,(0,0),1.0); o.append(cv2.resize(m,(W_//2,H_//2),interpolation=cv2.INTER_AREA)*w)
    o=np.stack(o); up=o.copy(); up[[1,3,4],:,:]*=np.float32([1,.3,.3])[:,None,None]; lo=o[:,int(H_/2*.58):]; return norm(up[:,:int(H_/2*.62)].ravel()),norm(lo.ravel())
def small(who,k,m):
    q=sprite(who,k,m)[0].astype(np.float32); q=cv2.resize(q,(max(1,round(q.shape[1]/4)),max(1,round(q.shape[0]/4))),interpolation=cv2.INTER_AREA); A=q[...,3]>127; c=q[...,:3]/np.maximum(q[...,3:]/255,.05); t=np.zeros(A.shape,np.uint8); t[A]=TONE_[((lab(c[A])[:,None]-L_[None])**2).sum(2).argmin(1)]; 
    if who=='brink': u=t[A]; u[blond(c[A])]=8; t[A]=u
    return t
def facing(an):
    if an<0 or an<1000 and an>=44: return None
    d=an//1000
    return [{'B','RB','LB'},{'R','RF'},{'F','LF','RF'},{'L','LF'},{'RB','B'},{'RF','F'},{'LF','F'},{'LB','B'}][d] if d<8 else None
OUT={}
for who,cs in(('low',(14,)),('brink',(15,16,17)),('mag',(18,))):
    C=[];V=[];VL=[];HP=[];HO=[]
    for f,s in FACE_[who].items():
        for k in rng(s):
            for m in(False,True):
                t=small(who,k,m)
                for h in headpatch(t,who): HP.append(h); HO.append((k,m,MIR[f] if m else f))
                for dx in range(-4,5):
                    for dy in(-1,0,1): u,v=parts(canvas(t,dx,dy)); C.append((k,m,MIR[f] if m else f)); V.append(u); VL.append(v)
    V=np.array(V,np.float32); VL=np.array(VL,np.float32); HP=np.array([h if len(h)>1 else np.zeros(13*19*2) for h in HP],np.float32); ks=sorted(set(C)); ix={c:i for i,c in enumerate(ks)}; own=np.array([ix[c] for c in C]); ho=np.array([ix[c] for c in HO]); print(who,V.shape,len(ks))
    pen=np.array([.012 if k in STEP[who] else 0 for k,m,f in ks]); fc=[f for k,m,f in ks]
    for c in cs:
        N=[];S=[];SL=[];SH=[]
        for i,f in enumerate(F2[c]):
            on=f[4]&FOLK[f[3]]; t=np.where(on,(CB if who=='brink' else CLASS)[f[3]],0)
            if on.sum()<150: continue
            u,v=parts(canvas(t)); N.append(i); S.append(u); SL.append(v); h=headpatch(t,who)[4]; SH.append(h if len(h)>1 else np.zeros(13*19*2))
        P=.62*(np.array(S,np.float32)@V.T)+.38*(np.array(SL,np.float32)@VL.T); Q=np.zeros((len(N),len(ks)),np.float32); np.maximum.at(Q.T,own,P.T); 
        PH=np.array(SH,np.float32)@HP.T; QH=np.zeros((len(N),len(ks)),np.float32); np.maximum.at(QH.T,ho,PH.T); Q=.66*Q+.34*QH-pen[None]
        for a,i in enumerate(N):
            g=facing(F2[c][i][8] if len(F2[c][i])>8 else -1)
            an_=F2[c][i][8] if len(F2[c][i])>8 else -1; j_=an_%1000; ST_=STAND[who]
            if an_>=0 and 21<=j_<=43: Q[a]-=np.array([0 if k in STEP[who] or k in ST_ else .3 for k,m,f in ks]) # turning round and setting off: nothing in the hands
            elif an_>=0 and 6<=j_<=9: Q[a]-=np.array([0 if k in IDLE[who] else .4 for k,m,f in ks])
            elif an_>=0 and j_>=44: Q[a]-=np.array([.1 if k in STEP[who] else 0 for k,m,f in ks])
            if g: Q[a]-=np.array([0 if f in g else (.5 if an_%1000<13 else .05) for f in fc])
        # neighbours of one movement: no needless change
        a=0
        while a<len(N):
            b=a+1; an=F2[c][N[a]][8] if len(F2[c][N[a]])>8 else -1
            while an>=0 and b<len(N) and N[b]==N[b-1]+1 and F2[c][N[b]][8]==an: b+=1
            D=Q[a].copy(); back=[]
            for j in range(a+1,b): g=int(D.argmax()); st=D[g]-.015; sw=st>D; back.append(np.where(sw,g,np.arange(len(D)))); D=np.maximum(D,st)+Q[j]
            z=int(D.argmax()); path=[z]
            for bk in back[::-1]: z=int(bk[z]); path.append(z)
            for j,z in zip(range(a,b),path[::-1]): OUT[c,N[j]]=(who,ks[z][0],ks[z][1],float(Q[j,z]))
            a=b
        sc=np.array([OUT[c,i][3] for i in N]); print(c,len(N),'median',np.median(sc),'worst',np.percentile(sc,[1,5,20]))
ST={'low':(65,10,15,60),'brink':(55,10,15,50),'mag':(55,10,15,50)}
for (c,i),v in list(OUT.items()): # he only stands there, or talks
    an=F2[c][i][8]; d=an//1000
    if an>=0 and an%1000 in(0,1,3,4,5) and d<8: a,b,e,g=ST[v[0]]; OUT[c,i]=(v[0],)+[(e,False),(a,True),(b,False),(a,False),(g,False),(a,True),(a,False),(g,True)][d]+(v[3],)
pickle.dump(OUT,open('remap.pkl','wb'))
