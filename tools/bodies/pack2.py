# suits.dat: the space suits and the painted people for all costumes. python3 pack2.py out
import sys; OUT=sys.argv[1]; sys.argv=['x']
from auto import *
import struct,zlib
R,_=pickle.load(open('auto.pkl','rb')); arts=[]; poses=[]; aid={}; log={}
def art(states): h,w=states[0].shape[:2]; q=states[0].astype(np.int16)>>2<<2; d=[np.diff(q,axis=1,prepend=0)&255]+[((p.astype(np.int16)>>2<<2)-q)&255 for p in states[1:]]; z=zlib.compress(b''.join(x.astype(np.uint8).transpose(2,0,1).tobytes() for x in d),9); arts.append(struct.pack('<4I',w,h,len(states),len(z))+z); return len(arts)-1
# What a colour of the game stands for: whoever turns his back has the same outline as from the front
TONES=np.float32([[225,135,100],[27,27,58],[190,78,8],[8,8,18],[85,50,28],[125,125,135],[245,245,245],[225,185,85],[150,60,10]]); TONE_=np.uint8([1,2,3,4,5,6,7,8,3])
CLASS=TONE_[((lab(np.clip(PL,0,255))[:,None]-lab(TONES)[None])**2).sum(2).argmin(1)]
def pose(c,on,px,x,y,kind,parts,rest=None):
    h,w=on.shape; m=np.where(on,CLASS[px],0).astype(np.uint8)|(0 if rest is None else rest.astype(np.uint8)<<7); poses.append(struct.pack('<6iI',c,w,h,x,y,kind,len(parts))+b''.join(struct.pack('<i3f2i',*(tuple(p)+(1.,0,0) if len(p)==3 else p)) for p in parts)+m.tobytes())
def part(who,k,m,z,e,x,y): # every drawing is stored once; the game mirrors, scales and cuts it
    if (who,k) not in aid: S=sprite(who,k,False); ys,xs=np.where(S[0][...,3]>3); b=(xs.min(),xs.max()+1,ys.min(),ys.max()+1); aid[who,k]=(art([s[b[2]:b[3],b[0]:b[1]] for s in S]),b,S[0].shape[1])
    a,b,W=aid[who,k]; ox=W-b[1] if m else b[0]; return a,x+ox*z/4,y+b[2]*z/4,z,int(bool(m)),max(1,int(round(e*4-b[2]*z))) if e else 0
# the space suits
os.chdir('/home/claude/work/suit'); sys.path.insert(0,'/home/claude/work/suit'); sys.argv=['x','/dev/null']; import build as S_; E=pickle.load(open('entries.pkl','rb')); ids={}
for e in E:
    c,i,v,x,y,on,px,ax,ay=e[:9]; who=S_.MAP[c][0]; k=(who if v[0]!='P' else 'pose',v,S_.SIZE.get(c,1))
    if k not in ids: ids[k]=art([np.round(S_.sprite(who,v,s,k[2])).astype(np.uint8) for s in range(3 if v.upper() in('F','A','S') else 1)])
    pose(c,on,px,x,y,0,[(ids[k],ax,ay)])
os.chdir(here)
def crop(f):
    on=f[4]; yy,xx=np.where(on); u0,u1,v0,v1=xx.min(),xx.max()+1,yy.min(),yy.max()+1; return on[v0:v1,u0:u1],f[3][v0:v1,u0:u1],f[1]-500+u0,f[2]-340+v0
def folkmap(px,on): o=np.zeros(on.shape,np.uint8); m=on&FOLK[px]; o[m]=1+(px[m]>>2)%60; return o
W_=(48,84)
def window(f,flip=False): # around the feet
    on,px,x,y=crop(f); t=np.zeros((W_[1],W_[0]),np.uint8); m=folkmap(px,on); h,w=m.shape
    if h>W_[1] or w>W_[0]: return None
    X=(W_[0]-w)//2; t[W_[1]-h:,X:X+w]=m[:,::-1] if flip else m; return t
KN={}
for c,(who,M) in MAP.items(): KN[who]=[(window(F[c][i]),M[i],c,i) for i in M if window(F[c][i]) is not None]
def known(f,who):
    a=window(f)
    if a is None: return None
    best=(0,None)
    for m in(False,True):
        b=a[:,::-1] if m else a
        for t,(k,mm),c,i in KN[who]:
            for dx in(-1,0,1):
                u=np.roll(t,dx,1); un=((b>0)|(u>0)).sum(); s=((b>0)&(u>0)&(np.abs(b.astype(int)-u)<3)).sum()/max(un,1)
                if s>best[0]: best=(s,(k,mm!=m))
    return best
plain=sprite
from lying import lying,web,swim,EXTRA,HEAD,SW
LIE=lying(); web(); swim(); RESTX={}
ARMS,HANGS=[(50,28),(60,25),(69,27),(69,19),(85,19),(86,31),(106,33),(106,40),(84,38),(82,50),(79,58),(77,65),(71,68),(70,73),(62,73),(63,63),(60,60),(57,68),(50,70),(41,72),(41,66),(47,62),(52,55),(60,46),(66,40),(67,35),(50,35)],[(54,30),(66,26),(72,27),(72,15),(88,15),(88,20),(106,20),(106,37),(86,37),(82,46),(80,56),(78,63),(73,68),(71,76),(62,76),(63,68),(62,64),(60,70),(51,70),(52,63),(60,57),(61,49),(65,42),(68,36),(54,37)]
def inweb(i,f): # Maggie in the web of room 44: the web stays, she is new
    k=904 if 21<=i<=37 else 905 if i==20 or 38<=i<=40 else 903 if 14<=i<=18 else 902 if i in(1,3,4,5,19) else 901; b=20<=i<=40
    m=np.zeros(f[4].shape,np.uint8); cv2.fillPoly(m,[np.int32(HANGS if b else ARMS)],1); e=np.ones((3,3),np.uint8); m&=cv2.dilate(cv2.morphologyEx((f[4]&(m>0)).astype(np.uint8),cv2.MORPH_OPEN,e),e)|((f[3]>=192)&np.isin(CLASS[f[3]],(1,2,4,7))); RESTX[127,i]=f[4]&(m==0)
    return [('mag',k,False,1,0,(80 if b else 77)-HEAD[k]+f[1]-500,(18 if b else 20)+f[2]-340)]
BUST={}
def bust(c,i,f): # Low behind the stones in the water, as far down as he is seen. He never moves.
    px,on=f[3],f[4]; cl=np.where(on&FOLK[px],CLASS[px],0); n_,l,st,_=cv2.connectedComponentsWithStats(np.isin(cl,(1,2,5)).astype(np.uint8),connectivity=8); ox,oy=f[1]-500,f[2]-340
    for j in range(1,n_):
        x,y,w,h,a=st[j]
        if 24<=w<=29 and 11<=h<=14 and 135<a<190 and (cl[l==j]==2).mean()>.6: BUST.setdefault(c,(x+ox,y-11+oy))
    if c not in BUST: return []
    X,Y=BUST[c]; H,W=on.shape; yy,xx=np.mgrid[0:H,0:W]; r=(xx+ox>=X)&(xx+ox<X+26)&(yy+oy>=Y)&(yy+oy<Y+24); mine=r&(cl>0)&(cl!=6)
    if (mine&(cl==2)).sum()<18: return []
    b=box('low',10,False,1); RESTX[c,i]=on&~mine; return [('low',10,False,1,b[2]+23,X+11.5-(b[0]+b[1])/2,Y-b[2])]
P26=[v[3] for k,v in pickle.load(open('/home/claude/work/objs/o.pkl','rb')).items() if k[0]==26][0].astype(int); BODY={}
def wet(i): # his body among the bubbles: middle and size
    if i in BODY: return BODY[i]
    f=F[77][i]; r,g,b=[P26[f[3]][...,j] for j in(0,1,2)]; br=(r>g+8)&(g>=b-4)&(r>45); nv=(b>50)&(r<45)&(g<50); sk=(g>170)&(b>150)|(r>150)&(g>80)&(b<170); m=(f[4]&(br|nv|sk)).astype(np.uint8); n_,l,st,_=cv2.connectedComponentsWithStats(m,connectivity=8); j=max(range(1,n_),key=lambda j:(br&(l==j)).sum()*2+st[j,4]*.2,default=None)
    if j is None: BODY[i]=None; return None
    q=l==j; q=cv2.morphologyEx(q.astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,2),np.uint8))>0 if st[j,4]>150 else q
    ys,xs=np.where(q) if q.any() else np.where(l==j); BODY[i]=((xs.min()+xs.max()+1)/2+f[1]-500,(ys.min()+ys.max()+1)/2+f[2]-340,float(np.hypot(np.ptp(xs)+1,np.ptp(ys)+1)),q); return BODY[i]
STROKE=[(2,8,918,0),(9,28,0,0),(31,43,918,1),(44,49,913,0),(50,51,914,0),(52,59,916,0),(60,62,915,0),(63,66,918,0),(67,79,917,0),(80,83,918,0),(84,88,911,0),(89,93,916,0),(94,104,915,0),(107,112,0,0)]
def swims(i,f):
    for a,b,k,mi in STROKE:
        if a<=i<=b and wet(i):
            k=k or(911 if i//4%2 else 912); near=[wet(j)[2] for j in range(max(a,i-3),min(b,i+3)+1) if wet(j)]; k+=10 if i<9 or 31<=i<107 else 0; z=float(np.clip(np.median(near)/np.hypot(*SW[k]),.18,1.6)); x,y,_,q=wet(i); w,h=[v*z for v in SW[k]]
            RESTX[77,i]=f[4]&(cv2.dilate(q.astype(np.uint8),np.ones((27,27)))==0); return [('low',k,bool(mi),round(z,3),0,x-w/2-.4,y-h/2-.4)]
    return None if i>=113 else []
def apart(c,i,f,whos,z): # several people, each one for himself; what is nobody stays as it is
    px,on=f[3],f[4]; folk=on&FOLK[px]&(CLASS[px]!=7); used=np.zeros_like(on); out=[]; B=40; n_,l,st,_=cv2.connectedComponentsWithStats(folk.astype(np.uint8),connectivity=8)
    for j in range(1,n_):
        m=l==j; cl=np.where(m,CLASS[px],0); a=m.sum()
        if a<(110 if c==197 else 230) or np.isin(cl,(3,9)).sum()<.22*a: continue
        x0,y0,w,h=st[j,:4]
        if c==197 and w>1.35*h or c==197 and i>=24: # she lies there
            r=np.where(m&np.isin(cl,(1,3,4,5,9)))[1].max() if i>=24 else x0+w-1; out.append(('mag',900,False,1,0,r+1-43.5+f[1]-500,y0+h-20.5+f[2]-340)); used|=m
            if i<24: continue
            q=np.zeros_like(m); q[:,:x0+18]=True; m=m&q&((CLASS[px]!=3)|(np.mgrid[0:m.shape[0],0:m.shape[1]][0]<y0+18))
        A=np.pad(m.astype(np.float32),B); R_=np.pad(PL[px],((B,B),(B,B),(0,0))); navy=(cl==2).sum()/a; grey=np.isin(cl,(6,)).sum()/a; best=None
        for w_ in whos:
            if w_=='low' and navy<.12 or w_=='brink' and grey<.08 or w_=='mag' and(navy>.16 or c==197): continue
            may={229:{10},197:{30,31,32,33,34,35,36,37,38,39,2} if i<28 else {20,21,22,23,55}}.get(c); t=match(w_,cv2.GaussianBlur(chan(w_,R_,A),(0,0),.9),None,None,z,None,()if may is None else set(range(100))-may)
            if t and (best is None or t[0][0]>best[1][0]): best=(w_,t[0])
        if best and best[1][0]*2>.33: w_,(s_,k,mi,x,y,e)=best; out.insert(0,(w_,k,mi,z,0,x-B+f[1]-500,y-B+f[2]-340)); used|=m
    if c==197 and i<12: out=[p for p in out if p[1]==900]; used[:]=False; used|=on&np.isin(l,[j for j in range(1,n_) if st[j,2]>1.35*st[j,3] and st[j,4]>230]) # he comes from behind the rock
    if out: RESTX[c,i]=on&~cv2.dilate(used.astype(np.uint8),np.ones((3,3))).astype(bool)
    return out
def sprite(who,k,m): # 28xx: the leap, turned by that many degrees
    if (who,k) in EXTRA: return [x[:,::-1] for x in EXTRA[who,k]] if m else EXTRA[who,k]
    if k<1000: return plain(who,k,m)
    o=[]
    for q in plain(who,k//100,m):
        h,w=q.shape[:2]; n_=int(np.hypot(h,w))+8; M=cv2.getRotationMatrix2D((w/2,h/2),-(k%100),1); M[:,2]+=[(n_-w)/2,(n_-h)/2]; o.append(cv2.warpAffine(q,M,(n_,n_),flags=cv2.INTER_AREA))
    return o
def box(who,k,m,z): ys,xs=np.where(scaled(sprite(who,k,m)[0],z)[...,3]>60); return xs.min()/4,(xs.max()+1)/4,ys.min()/4,(ys.max()+1)/4
def at(who,k,m,z,x,y): b=box(who,k,m,z); return who,k,m,z,0,x-(b[0]+b[1])/2,y-b[3]
# What no search finds. None: take what it has found, []: this is nobody
def dug(f): # Brink under the stones, and the two who come down to him
    px,on=f[3],f[4]; H,W=on.shape; yy,xx=np.mgrid[0:H,0:W]; X,Y=xx+f[1]-500,yy+f[2]-340; folk=on&FOLK[px]; left=folk&~((Y>=106)&(X>=138)&(X<=213)); out=[]; n_=f[6]
    lab_=cv2.connectedComponentsWithStats(cv2.dilate(left.astype(np.uint8),np.ones((5,5))),connectivity=8)
    comps=sorted([j for j in range(1,lab_[0]) if (left&(lab_[1]==j)).sum()>70],key=lambda j:-(left&(lab_[1]==j)).sum())[:3]; seen=set()
    for j in comps:
        m=left&(lab_[1]==j); cl=np.where(m,CLASS[px],0); navy=(cl==2).sum()/m.sum(); who='low' if n_<33 or navy>.10 or (n_>61) else 'mag' if m.sum()>250 and not((cl==5).sum()>25 and n_<50 and Y[m].mean()>80) else 'low'
        if who in seen: continue
        seen.add(who); B=70; A=np.pad(m.astype(np.float32),B); C=cv2.GaussianBlur(chan(who,np.pad(PL[px],((B,B),(B,B),(0,0))),A),(0,0),.9); s_,k,mi,x,y,e=match(who,C,None,None,1)[0]
        if s_*2>.18: out.append((who,k,mi,1,0,x-B+f[1]-500,y-B+f[2]-340))
    return out+[at('brink',26,False,1,176,134)]
def hand(c,i,f,o):
    if c==154 or c==211 and i not in(3,4,5): return []
    if c==58: return dug(f)
    if c==77: return swims(i,f)
    if c==127: return inweb(i,f)
    if c in(197,229,213): return apart(c,i,f,{197:('low',),229:('low','brink'),213:('low','brink','mag')}[c],.5 if c==197 else 1)
    if c==222 and i>=72: return []
    if c in(102,105,106): return bust(c,i,f)
    if i>=N0.get(c,0): return None
    if c==60: return [at('mag',22,True,1,144,125),at('brink',26,False,1,176,134)] if i<13 and i not in KEEP else [at('mag',20,True,1,147,123),at('brink',26,False,1,176,134)] if i==13 else None
    if c==53 and len(o)==1 and o[0][0]=='brink':
        nn,l,st,_=cv2.connectedComponentsWithStats((f[4]&FOLK[f[3]]).astype(np.uint8),connectivity=8); j=min((j for j in range(1,nn) if st[j,4]>150),key=lambda j:st[j,0]); p=o[0]
        return [at('mag',6 if i%2 else 4,True,p[6],st[j,0]+st[j,2]/2+f[1]-500,st[j,1]+st[j,3]+f[2]-340),(p[0],p[1],p[2],p[6],p[7],p[3],p[4])]
    if (c,i)==(126,44): b=np.where(f[4]&FOLK[f[3]]); return [at('brink',0,False,.9,55+0*b[0][0],20)] if False else []
    if c==67 and 11<=i<=14: ys,xs=np.where(f[4]&FOLK[f[3]]); return [at('brink',21,False,1,(xs.min()+xs.max()+1)/2+f[1]-500,ys.max()+1+f[2]-340)]
    if c==172 and o and np.mean([p[5] for p in o])*2<.33:
        for d in(1,-1,2,-2,3,-3,4,-4,5,-5,6,-6):
            q=R[c].get(i+d)
            if q and np.mean([p[5] for p in q])*2>=.40: return [(p[0],p[1],p[2],p[6],p[7],p[3],p[4]) for p in q]
    if c==189: return [at('low',22,True,.6,25,50),at('mag',27,True,.6,24,55)]
    if c==99 and i in(14,15,16): return [at('low',(2833,2842,2850)[i-14],True,1,(91,91,99)[i-14],(-3,2,9)[i-14])]
    if o and (c==71 and np.mean([p[5] for p in o])*2<.40 or c==102 or (c,i) in((158,1),(100,3),(34,1),(34,2),(34,3),(34,4))): # a head and no more
        w,k,m,x,y,s_,z,e=[p for p in o if p[0]=='low'][0] if any(p[0]=='low' for p in o) else o[0]
        if w!='low': w='low'; k,m=4,False
        return [(w,k,m,z,int(box(w,k,m,z)[2]+14*z),x,y)]
KEEP=()
n={0:0,'known':0,'auto':0,'hand':0}
for c in sorted(F):
    if c in(1,2,3,8,22,23): continue
    L=[]
    for i,f in enumerate(F[c]):
        on,px,x,y=crop(f); folk=on&FOLK[px]; rest=on&~folk; nn,l,st,_=cv2.connectedComponentsWithStats(rest.astype(np.uint8),connectivity=8); rest=np.isin(l,[j for j in range(1,nn) if st[j,4]>=5]); o=R.get(c,{}).get(i,[]); whos=[p[0] for p in o]
        if (c,i) in WALK: L.append((i,'known',[WALK[c,i]+(1,0)],None)); continue
        if c in MAP and i in MAP[c][1]: L.append((i,'known',[(MAP[c][0],)+MAP[c][1][i]+(1,0)],None)); continue
        if len(o)==1 and o[0][6]==1 and not o[0][7]:
            b=known(f,whos[0])
            if b and b[0]>.78: L.append((i,'known',[(whos[0],)+b[1]+(1,0)],rest if rest.sum()>12 else None)); continue
        h=hand(c,i,f,o)
        if h is not None:
            if h: L.append((i,'hand',[p[:5] for p in h],RESTX[c,i][np.ix_(np.arange(np.where(f[4].any(1))[0].min(),np.where(f[4].any(1))[0].max()+1),np.arange(np.where(f[4].any(0))[0].min(),np.where(f[4].any(0))[0].max()+1))] if (c,i) in RESTX else rest if c==58 and rest.sum()>12 else None,[p[5:7] for p in h]))
            else: L.append((i,0,[],None))
            continue
        if o and np.mean([p[5] for p in o])*2>.24: L.append((i,'auto',[p[:3]+p[6:8] for p in o],rest if rest.sum()>12 else None,[p[3:5] for p in o]))
        else: L.append((i,0,[],None))
    # where they stand
    P0={}
    for e in L:
        i=e[0]; f=F[c][i]
        if e[1]=='known': who,k,m,z_,e_=e[2][0]; q=sprite(who,k,m)[0]; on=f[4]&FOLK[f[3]]; foot=np.where(on.any(1))[0].max()+1+f[2]-340; top=np.where(on.any(1))[0].min(); hh=on.shape[0]-top; rows=np.where((q[...,3]>127).any(1))[0]; band=lambda a:np.where(a[int(a.shape[0]*.24):int(a.shape[0]*.48)])[1].mean()+.5; P0.setdefault((who,k,m,z_,e_),[]).append((i,band(on[top:])+f[1]-500-band(q[...,3]>127)/4,foot-(rows.max()+1)/4))
        elif e[1] in('auto','hand'):
            for p,(x,y) in zip(e[2],e[4]): P0.setdefault(p,[]).append((i,x,y))
    pos={}
    for p,v in P0.items():
        a=np.array([(x,y) for _,x,y in v])
        for i,x,y in v: near=a[(np.abs(a-(x,y))<=3).all(1)]; q=np.median(near,0); pos[p,i]=(round(q[0]*4)/4,round(q[1]*4)/4)
    for e in L:
        on,px,x,y=crop(F[c][e[0]]); n[e[1]]+=1; log.setdefault(c,[]).append(e[1])
        if not e[1]: pose(c,on,px,x,y,9,[]); continue
        ps=sorted(e[2],key=lambda p:pos[p,e[0]][1]); pose(c,on,px,x,y,2,[part(*p,*pos[p,e[0]]) for p in ps],e[3])
for o,w_,h_,q,x,y in LIE: pose(o,np.ones((h_,w_),bool),np.full((h_,w_),215,np.uint8),0,-h_,2,[(art([q]),x,y)])
P_=b''.join(poses); Z_=zlib.compress(P_,9); open(OUT,'wb').write(b'DRSZ'+np.clip(PL,0,255).astype(np.uint8).tobytes()+CLASS.tobytes()+struct.pack('<I',len(arts))+b''.join(arts)+struct.pack('<III',len(poses),len(P_),len(Z_))+Z_)
print(len(arts),'pictures',len(poses),'poses',os.path.getsize(OUT)//1024,'KB',n); print('left as they were:',{c:v.count(0) for c,v in log.items() if v.count(0)})
