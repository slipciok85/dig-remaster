# suits.dat: the space suits and the painted people for all costumes. python3 pack2.py out
import sys; OUT=sys.argv[1]; sys.argv=['x']
from auto import *
import struct,zlib
R,_=pickle.load(open('auto.pkl','rb')); arts=[]; poses=[]; aid={}; log={}
def art(states): h,w=states[0].shape[:2]; q=states[0].astype(np.int16)>>2<<2; d=[np.diff(q,axis=1,prepend=0)&255]+[((p.astype(np.int16)>>2<<2)-q)&255 for p in states[1:]]; z=zlib.compress(b''.join(x.astype(np.uint8).transpose(2,0,1).tobytes() for x in d),9); arts.append(struct.pack('<4I',w,h,len(states),len(z))+z); return len(arts)-1
# What a colour of the game stands for: whoever turns his back has the same outline as from the front
TONES=np.float32([[225,135,100],[27,27,58],[190,78,8],[8,8,18],[85,50,28],[125,125,135],[245,245,245],[225,185,85],[150,60,10]]); TONE_=np.uint8([1,2,3,4,5,6,7,8,3])
CLASS=TONE_[((lab(np.clip(PL,0,255))[:,None]-lab(TONES)[None])**2).sum(2).argmin(1)]
import ctypes,subprocess
subprocess.run(['gcc','-O2','-shared','-fPIC','-o','/tmp/keyhash.so',here+'/keyhash.c'],check=True); KH=ctypes.CDLL('/tmp/keyhash.so').keyof_; KH.restype=ctypes.c_uint32
def glance(m): # 8 x 10 fields: the kind of colour there is most of
    h,w=m.shape; o=bytearray()
    for j in range(10):
        for i in range(8): v=m[j*h//10:(j+1)*h//10,i*w//8:(i+1)*w//8]; o.append(int(np.bincount(v.ravel(),minlength=1).argmax()) if v.size else 0)
    return bytes(o)
def pose(c,on,px,x,y,kind,parts,rest=None): # nothing of the picture of the game is kept but a number that it is known by, and that rough look
    h,w=on.shape; m=np.ascontiguousarray(np.where(on,CLASS[px],0).astype(np.uint8)); key=KH(m.ctypes.data_as(ctypes.c_char_p),m.size,int(c),w,h,int(x),int(y)); t=b'\0' if rest is None or not rest.any() else b'\1'+np.packbits(rest.astype(np.uint8).ravel(),bitorder='little').tobytes()
    poses.append(struct.pack('<6iI',c,w,h,x,y,kind,len(parts))+b''.join(struct.pack('<i3f2i',*(tuple(p)+(1.,0,0) if len(p)==3 else p)) for p in parts)+struct.pack('<I',key)+glance(m)+t)
def part(who,k,m,z,e,x,y): # every drawing is stored once; the game mirrors, scales and cuts it
    if (who,k) in BEHIND:
        if (who,k) not in aid: aid[who,k]=behindart(who,k)
        a,ox,oy=aid[who,k]; return a,x+ox,y+oy,1,0,0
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
import torch as TO; TO.make(plain); TORCH=(68,137,138,158)
for c in TORCH: F[c]=[type(f)(list(f)[:4]+[f[4]&(f[3]>=8)]+list(f)[5:]) for f in F[c]] # the light of the torch is not a part of him
ARMS,HANGS=[(50,28),(60,25),(69,27),(69,19),(85,19),(86,31),(106,33),(106,40),(84,38),(82,50),(79,58),(77,65),(71,68),(70,73),(62,73),(63,63),(60,60),(57,68),(50,70),(41,72),(41,66),(47,62),(52,55),(60,46),(66,40),(67,35),(50,35)],[(54,30),(66,26),(72,27),(72,15),(88,15),(88,20),(106,20),(106,37),(86,37),(82,46),(80,56),(78,63),(73,68),(71,76),(62,76),(63,68),(62,64),(60,70),(51,70),(52,63),(60,57),(61,49),(65,42),(68,36),(54,37)]
WEBPAD=(26,14); WEBS={}
def webbed(k,X,Y): # threads that hold her: from where the old web ends to her, behind the body, and some wound around her. X, Y: where the picture lies
    if k in WEBS: return WEBS[k]
    q=EXTRA['mag',k]; h,w=q[0].shape[:2]; px,py=WEBPAD; H,W=h+8*py,w+8*px; body=np.zeros((H,W),np.uint8); body[4*py:4*py+h,4*px:4*px+w]=q[0][...,3]; rng=np.random.default_rng(k); S=4
    P=lambda x,y:np.float32([(x-X+px)*4,(y-Y+py)*4]) # game spots -> picture
    back=np.zeros((H,W,4),np.float32); front=back.copy()
    def thread(on,p,q_,col,t):
        p=p-(q_-p)/max(1e-3,np.hypot(*(q_-p)))*(9 if on is back else 0); n=max(4,int(np.hypot(*(q_-p))/14)); u=np.linspace(0,1,n+1)[:,None]; r=p*(1-u)+q_*u; r[1:-1]+=rng.normal(0,.9,(n-1,2)); a=np.zeros((H,W),np.uint8); b=a.copy(); c=a.copy(); pt=lambda v:np.round(v*16).astype(np.int32).reshape(1,-1,2)
        cv2.polylines(a,pt(r+np.float32([.8,1.])),False,150,int(t+1),cv2.LINE_AA,4); cv2.polylines(b,pt(r),False,255,int(t),cv2.LINE_AA,4); cv2.polylines(c,pt(r-np.float32([.6,1.3])),False,255,1,cv2.LINE_AA,4)
        for m,co in((a,np.float32([30,14,20])),(b,np.float32(col)),(c,np.float32(col)*1.25+6)): m=m.astype(np.float32)[...,None]/255; on[:]=on*(1-m)+np.dstack([np.full((H,W,3),co,np.float32),np.full((H,W),255,np.float32)])*m
    warm,red=(142,70,28),(92,34,26); hd=np.where(body[4*py:4*py+60].any(0))[0]; ys,xs=np.where(body>127); top=ys.min(); mid=lambda f:np.float32([xs[abs(ys-(top+f*(ys.max()-top)))<6].mean(),top+f*(ys.max()-top)])
    for (x,y),f,col in(((55.7,25.2),.27,warm),((69.4,24.6),.24,warm),((92,29.6),.30,red),((87.2,40.6),.38,red),((55.8,47.9),.55,warm),((51.4,53.2),.60,warm),((61.2,64.6),.62,warm),((74.2,68.6),.75,red),((84.2,56.6),.55,red),((38.4,67.8),.86,warm)): thread(back,P(x,y),mid(f),col,4)
    for f0,f1,col in((.355,.40,red),(.385,.42,warm),(.43,.41,red),(.56,.60,warm),(.60,.585,red),(.71,.75,red),(.80,.77,warm)): # around her
        l=lambda f:xs[abs(ys-(top+f*(ys.max()-top)))<3]; y0,y1=[top+f*(ys.max()-top) for f in(f0,f1)]; thread(front,np.float32([l(f0).min()-3,y0]),np.float32([l(f1).max()+3,y1]),col,3)
    front*=(cv2.dilate(body,np.ones((3,3),np.uint8)).astype(np.float32)/255)[...,None]; arms=np.zeros((H,W),np.float32); out=[]
    for z in q:
        b_=np.zeros((H,W,4),np.float32); b_[4*py:4*py+h,4*px:4*px+w]=z; o=back*(1-b_[...,3:]/255)+b_; o=o*(1-front[...,3:]/255)+front; out.append(np.round(o).clip(0,255).astype(np.uint8))
    EXTRA['mag',k+2000]=out; WEBS[k]=(px,py,body); return WEBS[k]
def inweb(i,f): # Maggie in the web of room 44: the web stays, she is new
    k=904 if 21<=i<=37 else 905 if i==20 or 38<=i<=40 else 903 if 14<=i<=18 else 902 if i in(1,3,4,5,19) else 901; b=20<=i<=40; X,Y=(80 if b else 77)-HEAD[k],18 if b else 20
    m=np.zeros(f[4].shape,np.uint8); cv2.fillPoly(m,[np.int32(HANGS if b else ARMS)],1); e=np.ones((3,3),np.uint8); m&=cv2.dilate(cv2.morphologyEx((f[4]&(m>0)).astype(np.uint8),cv2.MORPH_OPEN,e),e)|((f[3]>=192)&np.isin(CLASS[f[3]],(1,2,4,7)))
    px,py,body=webbed(k,X,Y); s=cv2.resize(body,(body.shape[1]//4,body.shape[0]//4),interpolation=cv2.INTER_AREA)>30; x0,y0=int(round(X-px)),int(round(Y-py)); H,W=m.shape # nothing of the old web lies on her
    yy,xx=np.where(s); yy=yy+y0; xx=xx+x0; ok=(yy>=0)&(yy<H)&(xx>=0)&(xx<W); m[yy[ok],xx[ok]]=1
    RESTX[127,i]=f[4]&(m==0); return [('mag',k+2000,False,1,0,X-px+f[1]-500,Y-py+f[2]-340)]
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
_un=lambda q:np.where(q[...,3:]>127,q[...,:3].astype(np.float32)/np.maximum(q[...,3:]/255.,.05),0)
def tones(q): A=q[...,3]>127; c=_un(q); t=np.zeros(A.shape,np.uint8); t[A]=TONE_[((lab(c[A])[:,None]-lab(TONES)[None])**2).sum(2).argmin(1)]; return t
def legs(t): r=np.where((t>0).any(1))[0]; a,b=r.min(),r.max()+1; h=b-a; s=np.isin(t[a+int(h*.5):a+int(h*.72)],(3,9)); return np.where(s)[1].mean()+.5,b
def place(who,k,m,z,f): t=tones(scaled(sprite(who,k,m)[0],z)); x,b=legs(t); X,B=legs(np.where(f[4],CLASS[f[3]],0)); return who,k,m,z,0,X+f[1]-500-x/4,B+f[2]-340-b/4
def hair(t,z=None): # the crown of the head and its middle
    n_,l,st,_=cv2.connectedComponentsWithStats((t==5).astype(np.uint8),connectivity=8); j=1+st[1:,4].argmax(); y=st[j,1]; return st[j,0]+st[j,2]/2,y
SHIFT57=float(os.environ.get('S57','6.8'))
# The rock he stands behind in room 57, as far as he can be seen: over the near ridge and left of the far one
ROCK=np.float32([(-60,-90),(60,-90),(52,-14),(48,-11),(45.4,-9.5),(43.2,-6.5),(41.5,-3.6),(39.6,-1.8),(38,-.2),(36.6,2),(35.3,4),(34.6,5),(34.2,4.7),(33,3.8),(31.5,4.2),(29.6,4.9),(28,5.7),(26.4,6.9),(24.8,8.2),(22.4,9.5),(20.3,10.8),(18,12.8),(16.6,15.2),(15,21),(-60,60)])+np.float32([SHIFT57,0])
CUTS={}
_r=np.array(sorted([(15,21),(16.6,15.2),(18,12.8),(20.3,10.8),(22.4,9.5),(24.8,8.2),(26.4,6.9),(28,5.7),(29.6,4.9),(31.5,4.2),(33,3.8),(34.2,4.7),(34.6,5),(35.3,4),(36.6,2),(38,-.2),(39.6,-1.8),(41.5,-3.6),(43.2,-6.5),(45.4,-9.5),(48,-11),(52,-14),(60,-22)]))+[SHIFT57,0]
ROCKLINE=(10,np.interp(np.arange(10,75),_r[:,0],_r[:,1])-.4)
_y=np.arange(-20,60)
def half(k,m,f,z=.64): # as he would stand there, and then only what the rock leaves
    q=scaled(sprite('low',k,m)[0],z); t=tones(q); t[int(t.shape[0]*.45):]=0; x,y=hair(t); o=np.where(f[4],CLASS[f[3]],0); X,Y=hair(o)
    px,py=round(X+f[1]-500-x/4),round(Y+f[2]-340-y/4); key=(k,m,px,py)
    if key not in CUTS: CUTS[key]=clipped('low',k,m,z,px,py,ROCKLINE)[1]
    return 'low',CUTS[key],False,1,0,px,py
    q=scaled(sprite('low',k,m)[0],z); t=tones(q); t[int(t.shape[0]*.45):]=0; x,y=hair(t); o=np.where(f[4],CLASS[f[3]],0); X,Y=hair(o); g=np.where((o>0).any(1))[0].max()+1-Y; return 'low',k,m,z,y/4+g+1.25,X+f[1]-500-x/4,Y+f[2]-340-y/4
def spread(s): return {i:(int(v.rstrip('m')),v.endswith('m')) for t in s.split(';') for n,v in [t.split()] for q in n.split(',') for a,b in [q.split('-') if '-' in q else (q,q)] for i in range(int(a),int(b)+1)}
FR=[(40,0),(41,1),(42,1),(42,1),(43,1),(43,1),(40,1),(41,0),(42,0),(42,0),(43,0),(43,0)]; BK=[(45,0),(16,0),(16,0),(16,0),(49,0),(49,0)]; BK+=[(k,1) for k,_ in BK]
T68=spread('0,19,91,92 91;1,2,27-36,107,118,123,125-128 90m;5,6,10-18,20,21,77,78,88,89,93-96,103-106 90;22,23,86,87 92;97-102 94;37,119-122 91m;24-26,108 65;7-9,80 65m;3,4,67-69 10;70-74,79,81-85,90 93;75,76 94;38-42,114,115,124 92m;109-113,117 93m;116 90m;107 90')
T68.update({55+i:(931+FR[(i-10)%12][0]-40+100*FR[(i-10)%12][1],False) for i in range(12)}); T68.update({43+i:(941+BK[(i-7)%12][0]-45+100*BK[(i-7)%12][1],False) for i in range(12)})
T68.update({i:(900+[86,86,85,88,89,89,86,85,87,88,89,89][j],False) for j,i in enumerate((138,1,2,129,130,131,132,133,134,135,136,137))})
T137=spread('0,23-31,43,70-73,77-81,84-89,15,16,60 55m;1,2 55;3-5,44-46 83;6-11,22,47-51,75,76,83,91,92 80;12,13,21,52,53 82;14,17-20,54-59,74,82,90 81;32,33 84;34,35 85;36,37,64 86;38,39,65-67 87;40-42,68,69 88;61 84m;62,63 89')
T138=spread('0,14-16 80m;1-4 55;5-9 83m;10-13 80m')
T158=spread('0-6,47-53 65;7-12,46 90m;13,14,45 91m;15,30-33,36,41,42 96;16-29,34,35,43 97;37-40,44 99')
def hand(c,i,f,o):
    if c in(68,137,138): k,m=(T68 if c==68 else T137 if c==137 else T138)[i]; return [place('low' if c==68 else 'brink',k,m,1,f)]
    if c==158: return [half(*T158[i],f)]
    if c in(153,154,155): # far away against the light
        ys,xs=np.where(f[4]); h=ys.max()+1-ys.min(); k,z=(951,.5) if h>29 else (952,.44) if h>24 else (953,.48) if h>17 else (954,.36); return [at('brink',k,False,z,(xs.min()+xs.max()+1)/2+f[1]-500,ys.max()+1+f[2]-340)]
    if c==211 and i not in(3,4,5): return []
    if c==58: return dug(f)
    if c==77: return swims(i,f)
    if c==127: return inweb(i,f)
    if c in(197,229,213): return apart(c,i,f,{197:('low',),229:('low','brink'),213:('low','brink','mag')}[c],.5 if c==197 else 1)
    if c==222 and i>=72 or c==126 and 69<=i<=72: return []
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
exec(open('scenes.py').read())
REMAP=pickle.load(open('remap.pkl','rb')); FIX={}
if os.path.exists('fix.pkl'): FIX=pickle.load(open('fix.pkl','rb')) # by hand
_step={'low':set(range(4))|{11,12,13,14,16,17,18}|set(range(30,50))|{61,62,63,66,67,68}|set(range(80,90)),'brink':set(range(4))|{11,12,13,14,16,17,18}|set(range(30,35))|set(range(40,50))|{51,52,53,56,57,58}|set(range(70,80))|set(range(100,110)),'mag':set(range(4))|{11,12,13,14,16,17,18}|set(range(30,35))|set(range(40,50))|{51,52,53,56,57,58}|set(range(70,90))}
def steps(c,i): f=F[c][i]; an=f[8] if len(f)>8 else -1; return an%1000==2 if an>=0 else WALK[c,i][1] in _step[WALK[c,i][0]]
KEEP=()
CUTLOG=[] # drawings that end in a straight line
n={0:0,'known':0,'auto':0,'hand':0}
for c in sorted(F):
    if c in(1,2,3,8,22,23): continue
    L=[]
    for i,f in enumerate(F[c]):
        on,px,x,y=crop(f); folk=on&FOLK[px]; rest=on&~folk; nn,l,st,_=cv2.connectedComponentsWithStats(rest.astype(np.uint8),connectivity=8); rest=np.isin(l,[j for j in range(1,nn) if st[j,4]>=5]); o=R.get(c,{}).get(i,[]); whos=[p[0] for p in o]
        h=scene(c,i,f)
        if h is not None:
            r_=RESTX.get((c,i)); ys_,xs_=np.where(f[4]); L.append((i,'hand',[q[:5] for q in h],None if r_ is None or not r_.any() else r_[ys_.min():ys_.max()+1,xs_.min():xs_.max()+1],[q[5:7] for q in h])); continue
        if c in TORCH: h=hand(c,i,f,o); L.append((i,'hand',[q[:5] for q in h],None,[q[5:7] for q in h])); continue
        if (c,i) in FIX: q=FIX[c,i]; L.append((i,'known',[q[:3]+(q[3] if len(q)>3 else 1,0)],rest if len(q)>4 and rest.sum()>12 else None)); continue
        if (c,i) in WALK and (steps(c,i) or F[c][i][8]%1000 in(11,12) or not(c in MAP and i in MAP[c][1] or (c,i) in REMAP and F[c][i][8]>=0)): L.append((i,'known',[WALK[c,i]+(1,0)],None)); continue
        if c in MAP and i in MAP[c][1]: L.append((i,'known',[(MAP[c][0],)+MAP[c][1][i]+(1,0)],None)); continue
        if (c,i) in REMAP and F[c][i][8]>=0: L.append((i,'known',[REMAP[c,i][:3]+(1,0)],None)); continue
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
        if e[1]=='known': who,k,m,z_,e_=e[2][0]; q=sprite(who,k,m)[0]; on=f[4]&FOLK[f[3]]; foot=np.where(on.any(1))[0].max()+1+f[2]-340; top=np.where(on.any(1))[0].min(); hh=on.shape[0]-top; rows=np.where((q[...,3]>127).any(1))[0]; band=lambda a:np.where(a[int(a.shape[0]*.24):int(a.shape[0]*.48)])[1].mean()+.5; P0.setdefault((who,k,m,z_,e_),[]).append((i,band(on[top:])+f[1]-500-band(q[...,3]>127)*z_/4,foot-(rows.max()+1)*z_/4))
        elif e[1] in('auto','hand'):
            for p,(x,y) in zip(e[2],e[4]): P0.setdefault(p,[]).append((i,x,y))
    pos={}
    for p,v in P0.items():
        a=np.array([(x,y) for _,x,y in v])
        for i,x,y in v: near=a[(np.abs(a-(x,y))<=3).all(1)]; q=np.median(near,0); pos[p,i]=(round(q[0]*4)/4,round(q[1]*4)/4)
    for e in L: CUTLOG+=[(c,e[0],q) for q in e[2] if q[4]]
    for e in L:
        on,px,x,y=crop(F[c][e[0]]); n[e[1]]+=1; log.setdefault(c,[]).append(e[1])
        if not e[1]: pose(c,on,px,x,y,9,[]); continue
        ps=e[2] if c in INORDER and e[1]=='hand' else sorted(e[2],key=lambda p:pos[p,e[0]][1]); pose(c,on,px,x,y,2,[part(*p,*pos[p,e[0]]) for p in ps],e[3])
for o,w_,h_,q,x,y in LIE: pose(o,np.ones((h_,w_),bool),np.full((h_,w_),215,np.uint8),0,-h_,2,[(art([q]),x,y)])
P_=b''.join(poses); Z_=zlib.compress(P_,9); open(OUT,'wb').write(b'DRS4'+(np.clip(PL,0,255).astype(np.uint8)*(np.arange(256)>=192)[:,None].astype(np.uint8)).tobytes()+CLASS.tobytes()+struct.pack('<I',len(arts))+b''.join(arts)+struct.pack('<III',len(poses),len(P_),len(Z_))+Z_)
pickle.dump([(c,F_i) for c,v in log.items() for F_i,t in enumerate(v) if not t],open('left.pkl','wb')); print(len(arts),'pictures',len(poses),'poses',os.path.getsize(OUT)//1024,'KB',n); print('left as they were:',{c:v.count(0) for c,v in log.items() if v.count(0)})

pickle.dump(CUTLOG,open('cuts.pkl','wb'))
