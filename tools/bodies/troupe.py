# Whole painted people for the HD style, the face a part of the sprite. python3 troupe.py -> d<costume>.pkl for pack.py
import sys,os,pickle,cv2,numpy as np,contextlib,io
here='/home/claude/work/bodies'; os.chdir('/home/claude/work/heads'); sys.path.insert(0,'/home/claude/work/heads')
with contextlib.redirect_stdout(io.StringIO()): from frames import read,P as PALS
os.chdir(here); PL=np.array(PALS[15],np.float32); PP=pickle.load(open('people.pkl','rb'))
for w_,ks_ in dict(low=(11,16),brink=(11,16,41,49),mag=(11,16,46,47)).items(): # the other foot is up there
    for k_ in ks_: PP[w_][0][k_//10][k_%10]=PP[w_][0][k_//10][k_%10][:,::-1].copy()
GAIN={'low':dict(navy=(.96,.96,.9),boot=(.8,.8,.76),hair=(1.22,1.2,1.15)),'brink':dict(navy=(1.05,1.02,1.05),boot=(1,1,1.1),hair=(1.0,1.03,1.3)),'mag':dict(boot=(.7,.7,.85),hair=(.95,.95,1.2))}
FACE={'low':{5:((15,20.4,42.4),[(22.4,27.4,3.4)],(14.6,22.4,40.6,46.6)),0:((15,20.6,42.6),[(22.4,27.2,3.4)],(14.6,22.6,40.8,46.8)),12:((15.6,22,42.4),[(23.9,26.8,3.6)],(15,23.4,40.6,46.6)),10:((27.4,39,41.4),[(25.6,25.8,4.2),(41,25.8,4.2)],(26.4,40.2,39.6,45.4))},
'brink':{5:((17.2,23.6,42.6),[(24.4,27.4,3.6)],(16.8,25,40.6,46.8)),0:((17,23.8,42.2),[(23.4,27.1,3.6)],(16.6,25,40.4,46.4)),12:((17.4,24.8,41.9),[(26.4,26.9,3.8)],(17,26,40,46)),10:((27.4,38,40.6),[(26,25.7,4),(39,25.7,4)],(26.4,39.4,38.8,44.6))},
'mag':{5:((12.2,18.4,47.1),[(21.6,30.9,3.8)],(11.8,19.4,44.4,50.6)),0:((10.8,17,47.1),[(19.9,30.7,3.8)],(10.2,18.2,44.4,50.4)),12:((12,18.4,46.2),[(22.2,30.3,3.8),(11.2,30.6,1.4)],(11.4,19.6,43.6,49.8)),10:((27.2,37.2,45.4),[(23.7,30,4.2),(39.7,30,4.2)],(26,38.6,42.6,49.2))}}
SC3={'low':.84,'brink':.87,'mag':.96}; TALL={'low':64,'brink':65,'mag':63}
KEYS={'low':dict(navy=((30,30,62),(27,28,54)),orange=((204,82,8),(188,73,3)),skin=((222,138,98),(221,136,110)),boot=((26,26,58),(18,18,40)),hair=((60,36,26),(58,34,20)),grey=((118,120,124),(116,117,130))),
'brink':dict(navy=((24,28,50),(27,28,54)),orange=((190,74,8),(188,73,3)),skin=((220,136,92),(221,136,110)),boot=((22,26,42),(18,18,40)),hair=((190,140,64),(188,142,72)),grey=((140,142,158),(142,144,158))),
'mag':dict(white=((240,240,240),(240,240,240)),orange=((186,72,8),(188,73,3)),skin=((214,134,92),(221,138,108)),boot=((38,44,66),(22,24,46)),hair=((20,20,28),(17,17,34)))}
lab=lambda q:cv2.cvtColor((np.float32(q)/255).reshape(-1,1,3),cv2.COLOR_RGB2LAB).reshape(-1,3)
def tall(who,k): q=src(who,k); return np.ptp(np.where((q[...,3]>127).any(1))[0])+1
DG={'low':60,'brink':50,'mag':50} # from here ten poses turned by half a right angle, five of them from behind, then ten gestures
UPNEW={'low':{110,111,115,116,119,120,126,127,128,134},'brink':{110,111,115,116},'mag':{91,99}}
def UP(who,k):
    if k>=(90 if who=='mag' else 110): return k in UPNEW[who]
    return k>=DG[who] and not(who=='brink' and (84<=k<90 or 90<=k<100 and k!=96) or who=='low' and 100<=k<110 and k not in(102,103)) or k<20 or 30<=k<35 or 40<=k<50 or (who=='low' and 30<=k<40) # he stands or walks: hair above, boots below
FSX={('low',22):.985,('low',23):.945,('low',24):.975,('low',25):.945,('low',26):1.0,('low',27):.945,('brink',22):.985,('brink',23):.945,('mag',18):.93,('mag',19):.9,('low',4):.856,('low',5):.856,('low',10):.905,('low',11):.91,('low',18):.99,('low',19):.965,('low',20):.92,('low',21):.92,('brink',4):.965,('brink',5):.965,('brink',7):.97,('brink',16):.985,('brink',17):.985,('brink',18):.957,('brink',19):.957,('mag',4):.99,('mag',5):.99,('mag',7):.90}
FC={}
def FS(who,k): # how large he was drawn there, against the first sheet: five pictures in a row
    if k<5: return 1
    r=k//5
    if (who,r) not in FC: FC[who,r]=FSX.get((who,r)) or float(np.median([tall(who,r*5+i) for i in range(5)])/PP[who][1])
    return FC[who,r]
def src(who,k): return PP[who][0][k//10][k%10]
def ref(who,k):
    q=src(who,k); A=q[...,3]>127; y0=np.where(A.any(1))[0][0]; m=int(np.median(np.concatenate([np.where(A[y])[0] for y in range(y0,y0+20)]))); return q,max(0,m-32),y0
SHADE={'low':dict(orange=(119,39,4),skin=(150,82,54),grey=(80,80,82)),'brink':dict(orange=(119,39,4),skin=(142,76,52),grey=(97,99,122),hair=(128,88,40)),'mag':dict(orange=(119,39,4),skin=(142,78,50),white=(170,170,176))}
def label(who,c):
    K=KEYS[who]; n=list(K); P=[K[i][0] for i in n]+list(SHADE[who].values()); I=np.array(list(range(len(n)))+[n.index(i) for i in SHADE[who]]); d=((lab(c)[:,None]-lab(P)[None])**2*np.float32([.5,1.3,1.3])).sum(2); return I[d.argmin(1)].reshape(c.shape[:2]),n
def lines(who,q): # hair and boots, and the shirt, are all dark: where they are tells them apart
    A=q[...,3]/255; c=np.where(A[...,None]>.05,q[...,:3]/np.maximum(A[...,None],.05),0).astype(np.float32); l,n=label(who,c); return A,c,l,n
MED={}
def medians(who,sheet):
    if (who,sheet) in MED: return MED[who,sheet]
    acc={}
    for q in PP[who][0][sheet]:
        A,c,l,n=lines(who,q); ok=cv2.erode((A>.95).astype(np.uint8),np.ones((3,3)))>0
        for i,k in enumerate(n): m=ok&(np.abs(c-np.float32(KEYS[who][k][0])).max(2)<52); acc.setdefault(k,[]).append(c[m][::3])
    MED[who,sheet]={k:np.median(np.concatenate(v),0) for k,v in acc.items() if sum(map(len,v))>50}; return MED[who,sheet]
def states(who,k):
    q=src(who,k); best=None; s3=FS(who,k)
    for r in (5,0,12,10):
        R,rx,ry=ref(who,r); t=R[ry+14:ry+50,rx+12:rx+44].copy(); 
        if s3!=1: t=cv2.resize(t,None,fx=s3,fy=s3,interpolation=cv2.INTER_AREA)
        a=q[...,:3]; h=min(q.shape[0],t.shape[0]+(60 if UP(who,k) else 400)); 
        if q.shape[1]<t.shape[1]: continue
        m=cv2.matchTemplate(a[:h].astype(np.float32),t[...,:3].astype(np.float32),cv2.TM_CCOEFF_NORMED); _,v,_,(x,y)=cv2.minMaxLoc(m)
        if best is None or v>best[0]: best=(v,r,x-12*s3,y-14*s3)
    v,r,ox,oy=best
    if v<.62 or DG[who]<=k<DG[who]+5 or who!='low' and k in(36,39,45,46,47,48,49) or who=='low' and k in(45,46,47,48,49,51,54,59): return [q],v
    (m0,m1,mY),eyes,(c0,c1,d0,d1)=FACE[who][r]; h,w=q.shape[:2]; yy,xx=np.mgrid[0:h,0:w].astype(np.float32); X,Y=(xx-ox)/s3,(yy-oy)/s3; ink=np.float32([56,26,20]); inside=cv2.erode((q[...,3]>240).astype(np.uint8),np.ones((3,3))).astype(np.float32)[...,None]
    sk=q[int(oy+36*s3):int(oy+42*s3),int(ox+(26 if r!=10 else 28)*s3):int(ox+(34 if r!=10 else 36)*s3),:3].reshape(-1,3); skin=np.median(sk,0)
    ell=lambda cx,cy,a,b:np.clip((1-np.sqrt(((X-cx)/a)**2+((Y-cy)/b)**2))*min(a,b)/.8+.5,0,1)[...,None]
    rect=lambda x0,x1,y0,y1,s=1.2:(np.clip((X-x0)/s+.5,0,1)*np.clip((x1-X)/s+.5,0,1)*np.clip((Y-y0)/s+.5,0,1)*np.clip((y1-Y)/s+.5,0,1))[...,None]
    def lay(p,m,col): m=m*inside; o=p.copy(); o[...,:3]=p[...,:3]*(1-m)+np.float32(col)*m; return o
    mid=(m0+m1)/2; op=lay(q,rect(c0,c1,d0,d1),skin); lip=[150,62,52] if who=='mag' else ink; op=lay(op,ell(mid,mY+.9,(m1-m0)*.42,3.0),lip); op=lay(op,ell(mid,mY+.9,(m1-m0)*.33,2.0),[74,26,24]); bl=q
    for ex,ey,hw in eyes: bl=lay(bl,rect(ex-hw,ex+hw,ey-1.9,ey+2.7),skin*.95); bl=lay(bl,rect(ex-hw,ex+hw,ey+.9,ey+2.0,.8),ink)
    return [q,op,bl],v
SOFT,FINE=.70,.92
def finish(who,k,q,headrow): # as soft as the places, the face a little sharper; one set of colours for all sheets
    A,c,l,n=lines(who,q); h=q.shape[0]; yy=np.arange(h)[:,None]; M=medians(who,k//10); t=np.ones_like(c); dark=[i for i,x in enumerate(n) if x in('navy','boot','hair')]
    low=yy>h*(.80 if UP(who,k) else 2)
    for i,x in enumerate(n):
        if x in GAIN[who]: t[l==i]=GAIN[who][x]
        elif x in M: t[l==i]=np.clip((np.float32(KEYS[who][x][1])+5)/(M[x]+5),.7,1.35)
    # below the knees everything dark is a boot, on the head it is hair
    if UP(who,k):
        d=np.isin(l,dark)
        for x,m in(('boot',d&low),('hair',d&(yy<h*.15))):
            t[m]=GAIN[who][x]
    c=c*cv2.GaussianBlur(t,(0,0),1.0); H=round(h*SCALE[who]*(1/FS(who,k))); W=round(q.shape[1]*SCALE[who]*(1/FS(who,k))*1.24)
    p=np.dstack([c*A[...,None],A*255]).clip(0,255).astype(np.float32)
    # thin lines of the clothes grow weaker, like in the other pictures of the game
    e=np.ones((3,3)); shut=cv2.morphologyEx(p[...,:3],cv2.MORPH_CLOSE,e); inn=cv2.erode((A>.97).astype(np.uint8),np.ones((5,5))).astype(np.float32)[...,None]; body=p.copy(); body[...,:3]=p[...,:3]+(shut-p[...,:3])*inn*.18
    def at(p,part,sharp): s=cv2.resize(p,(max(1,round(W*part)),max(1,round(H*part))),interpolation=cv2.INTER_AREA); s=cv2.resize(s,(W,H),interpolation=cv2.INTER_CUBIC); return s+(s-cv2.GaussianBlur(s,(0,0),1.1))*sharp
    a,b=at(body,SOFT,.45),at(p,FINE,.45); y=np.arange(H)[:,None,None]
    if headrow is None: m=np.zeros((H,W,1),np.float32)
    else: x0,x1,y0,y1=[v*SCALE[who]*(1/FS(who,k)) for v in headrow]; x0*=1.24; x1*=1.24; xx=np.arange(W)[None,:,None]; m=np.clip((y1-y)/4+.5,0,1)*np.clip((y-y0)/3+1,0,1)*np.clip((xx-x0)/4+.5,0,1)*np.clip((x1-xx)/4+.5,0,1)
    s=a+(b-a)*m; al=s[...,3:]/255; d=cv2.GaussianBlur(np.minimum(cv2.distanceTransform((s[...,3]>127).astype(np.uint8),cv2.DIST_L2,5),14),(0,0),3); gx,gy=cv2.Sobel(d,-1,1,0,scale=1/8),cv2.Sobel(d,-1,0,1,scale=1/8); s[...,:3]*=np.clip(1.0+.12*(gx*.8+gy*.45),.84,1.12)[...,None]
    s[...,3]=np.clip((cv2.GaussianBlur(s[...,3],(0,0),.6)-127)*1.25+127,0,255); s[...,:3]=np.minimum(np.clip(s[...,:3],0,255),s[...,3:]); return np.round(s).astype(np.uint8)
SCALE={w:TALL[w]*4/PP[w][1] for w in PP}; CACHE={}
def sprite(who,k,m):
    if (who,k) not in CACHE:
        S,v=states(who,k); q=S[0]; hr=None
        A=q[...,3]>127; f3=FS(who,k)
        if len(S)>1: # where the head is
            _,rx,ry=ref(who,5); y0=np.where(A.any(1))[0][0]
        l,n=label(who,np.where(q[...,3:]>12,q[...,:3]/np.maximum(q[...,3:]/255,.05),0)); hair=(l==n.index('hair'))&A
        if k not in(24,26,27,28): 
            ys,xs=np.where(A); y0=ys.min(); top=hair[:int(y0+(75 if UP(who,k) else 400))]; nn,ll,ss,cc=cv2.connectedComponentsWithStats(cv2.morphologyEx(top.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3)))); 
            if nn>1: j=1+ss[1:,4].argmax(); hx,hy,hw,hh=ss[j,:4]; hr=(hx-14,hx+hw+10,hy-4,hy+60*f3)
        CACHE[who,k]=[finish(who,k,x,hr) for x in S]
    return [x[:,::-1] for x in CACHE[who,k]] if m else CACHE[who,k]
def T(s):
    o={}
    for t in s.split(';'):
        n,v=t.split(); m=v.endswith('m'); v=int(v.rstrip('m'))
        for q in n.split(','):
            a,b=q.split('-') if '-' in q else (q,q)
            for i in range(int(a),int(b)+1): o[i]=(v,m)
    return o
MAP={14:('low',T('0,4,5,11,15,23,28,40,54,55,63-68,76-79 5;1 0;2 1;3 2;6-10,17-22,29,61,81-83 6;12-14,16,80 7;24-27,62,84 8;30,49 19;31 18;32 17;33 13m;34 14m;35,53 5m;36,60 11;37 11m;38 10;39 12;41,59 19m;42 18m;43 17m;44 13;45 14;46 16;47 16m;48 18;50 0m;51 1m;52 2m;56 16m;57,58 18m;69-75 9')),
16:('brink',T('0,3,27,28,45,53,61 5;1 0;2 1;4,5,7,8,10-12 15;6 19m;9 28;13,14 29;15 19;16 18;17 17;18 13m;19 14m;20 12m;21 11;22,42 5m;23 13m;24 11m;25 10;26,30 12;29 13;31 19m;32 18m;33 17m;34 13;35 14;36,46 16;37,47 16m;38 18;39 0m;40 1m;41 2m;43 13;44 14;48 18m;49 14;50 13;51 18;52 18m;54-60 25')),
18:('mag',T('0,3-15,46,54,65 5;1 0;2 1;16,18,19,21,22,58,69 15;17,37,59 19;20 28;23,24,42,62,74,87,88,94,104 5m;25-27 25m;28-36,72,73,97-101 7m;38,40 18;39 17;41,44 14m;43 13m;45 10;47 14;48,63 13;49,71 12;50,70 19m;51 18m;52 17m;53,64 14;55,57,67 16;56,66,68 16m;60 1m;61 2m;75-79,95,96,102,103 6m;80-82,89-93 8m;83-86 9m'))}
NEW={'low':{5:65,6:70,7:74,8:72,9:76,12:66,13:67,14:68,17:61,18:62,19:60},'brink':{5:55,6:67,7:64,8:62,12:56,13:57,14:58,17:51,18:52,19:50},'mag':{5:55,6:60,7:61,8:63,9:62,12:56,13:57,14:58,17:51,18:52,19:50}}
MAP={c:(who,{i:(NEW[who].get(k,k),m) for i,(k,m) in M.items()}) for c,(who,M) in MAP.items()}
if __name__=='__main__':
    F={}
    for f in read(): F.setdefault(f[0],[]).append(f)
    for c,(who,M) in MAP.items():
        put_=[]; body={}
        for i,f in enumerate(F[c]):
            if i not in M: print(c,'without',i); continue
            key=M[i]; body.setdefault(key,sprite(who,*key)); q=body[key][0]; on=f[4]; foot=np.where(on.any(1))[0].max()+1+f[2]-340; rows=np.where((q[...,3]>127).any(1))[0]; band=lambda a:np.where(a[int(a.shape[0]*.24):int(a.shape[0]*.48)])[1].mean()+.5
            put_.append((i,key,band(on)+f[1]-500-band(q[...,3]>127)/4,foot-(rows.max()+1)/4))
        P0={}
        for i,key,x,y in put_: P0.setdefault(key,[]).append((x,y))
        out={i:(key,*[round(v*4)/4 for v in np.median(np.array(P0[key]),0)],None) for i,key,x,y in put_}; pickle.dump((body,out),open(f'd{c}.pkl','wb')); print(c,who,len(out),'of',len(F[c]),'sprites',len(body),'talking',sum(len(b)>1 for b in body.values()))
