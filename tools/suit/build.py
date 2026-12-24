# suits.dat: which painted suit stands for which picture of the costumes in space, and where. python3 build.py out
import sys,pickle,struct,zlib,cv2,numpy as np
S=pickle.load(open('sprites.pkl','rb')); F=pickle.load(open('/tmp/suitframes.pkl','rb')) if len(sys.argv)<3 else pickle.load(open(sys.argv[2],'rb'))
def R(s): # "0 F;1,2 A": F front, A three quarters, S side, C from behind at an angle, B back, P0..P4 working; small letters: mirrored
    o={}
    for t in s.split(';'):
        n,v=t.split()
        for q in n.split(','):
            a,b=(q.split('-')+[q])[:2] if '-' in q else (q,q)
            for i in range(int(a),int(b)+1): o[i]=v
    return o
MAP={1:('low',R('0 F;1,2 A;3,4 B;5-10 P4;11 c;12-16 P3;17,18 B;19,20 c;21 s;22-24 a;25,26 F;27 A;28 S;29 A;30,31 C;32,33 B;34,35 a;36 B;37,38 C;39 A')),
2:('mag',R('0 F;1,2 A;3-5 B;6 C;7 c;8 s;9-12 a;13,14 F;15,16 A;17 S;18 A;19,20 C;21 B;22 c;23,24 a;25 B;26 C;27 c;28,29 A')),
3:('brink',R('0 F;1-3 A;4,5 B;6 C;7,8 c;9 s;10-13 a;14,15 F;16 A;17 S;18 A;19,20 C;21 A;22 B;23,24 c;25-27 a;28 C')),
22:('brink',R('0 F;1-3 A;4,5 B;6 c;7 s;8-10 a;11,12 F;13 A;14 S;15 A;16,17 C;18 B;19,20 c;21,22 a;23 C;24 c;25 a;26,27 A')),
23:('mag',R('0 F;1,2 A;3-5 B;6 C;7 c;8 s;9-11 a;12,13 F;14 A;15 S;16,17 C;18 A;19 B;20 c;21,22 a;23 B;24 C;25 c;26 a;27 A')),
8:('low',R('0-3 A;4-14 P0;15,16 P1;17-19 P2;20,21 S;22 A'))}
V={'F':0,'A':1,'S':2,'C':3,'B':4}; SIZE={8:.715}
G=[(248,248,250),(232,232,234),(208,208,211),(181,181,185),(143,143,148),(103,103,109),(62,62,70),(22,22,28)]
C=[(236,168,24),(172,122,22),(205,28,20),(140,16,14),(215,143,115),(187,119,87),(159,99,67),(121,74,46),(74,46,32),(38,27,24),(206,164,84),(158,117,54),(52,74,92),(30,44,58)]
PAL=np.array(G+C,np.float32); FINE=2.3; cache={}
def lab(a): return cv2.cvtColor((np.asarray(a,np.float32)/255).reshape(-1,1,3),cv2.COLOR_RGB2LAB).reshape(-1,3)
def plain(q,s,W,H): # as plain as the other figures: the greys of the game, few folds, no thin lines. q premultiplied, W x H at four times the game
    al=q[...,3:]/255; c=np.where(al>.02,q[...,:3]/np.maximum(al,.02),30); k=max(1,round(.42/s)) # one line of a pencil
    e=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k+1,2*k+1)); shut=cv2.morphologyEx(c.astype(np.float32),cv2.MORPH_CLOSE,e)
    inner=cv2.erode(al,np.ones((4*k+1,)*2))[...,None]; h=q.shape[0]; face=np.clip((h*.27-np.arange(h))/(h*.03),0,1)[:,None,None] # the head keeps some of its lines, the rim all of them
    c=c+(shut-c)*inner*(.55-.50*face)
    w,hh=round(W/4*FINE),round(H/4*FINE); p=np.dstack([c*al,al*255]).astype(np.float32); p=cv2.resize(p,(w,hh),interpolation=cv2.INTER_AREA); A=p[...,3]/255; c=np.clip(p[...,:3]/np.maximum(A[...,None],.02),0,255).astype(np.float32)
    c=cv2.bilateralFilter(c,5,20,1.4); L=lab(c); P=lab(PAL); d=((L[:,None]-P[None])**2*np.array([1,1.5,1.5])).sum(2)
    chroma=np.hypot(L[:,1],L[:,2]); d[:,len(G):]+=np.where(chroma<17,900,0)[:,None]; d[:,:len(G)]+=np.where(chroma>24,900,0)[:,None]
    # each colour as an area of its own with a smooth outline
    m=np.exp(-d/110); m/=m.sum(1,keepdims=True); m=m.reshape(hh,w,-1); M=np.dstack([cv2.resize(m[...,i],(W,H),interpolation=cv2.INTER_CUBIC) for i in range(m.shape[2])]); M=cv2.GaussianBlur(M,(0,0),1.0) if False else np.dstack([cv2.GaussianBlur(M[...,i],(0,0),.8) for i in range(M.shape[2])])
    M=np.clip(M,0,1)**4; M/=M.sum(2,keepdims=True)+1e-9; o=M@PAL; A=cv2.GaussianBlur(cv2.resize(A,(W,H),interpolation=cv2.INTER_CUBIC),(0,0),1.1); A=np.clip((A-.5)*2.0+.5,0,1)
    return np.dstack([o*A[...,None],A*255]).astype(np.float32)
TONE=dict(skin=(221,136,109),low=(68,38,24),mag=(20,20,32),brink=(192,144,72)) # one skin and one hair for each, in the helmet and without
def tone(c,A,who,part=.27): # c: RGB, the head is the upper part
    h=c.shape[0]; r,g,b=c[...,0],c[...,1],c[...,2]; yy=np.arange(h)[:,None]; skin=(r>g*1.22)&(g>b*1.12)&(b>g*.42)&(r>120)&(A>.5)&(g>r*.5); k=np.ones_like(c)
    if skin.sum()>40: k[skin]=np.clip((np.float32(TONE['skin'])+4)/(np.median(c[skin],0)+4),.5,1.8)
    top=(yy<h*.17)&(A>.5)
    if who=='brink': hair=top&(r>120)&(g>r*.62)&(b<g*.72)&~skin&(r-b>50)
    elif who=='mag': hair=top&(r<95)&(r+g+b<240)&(abs(r-b)<40)
    else: hair=top&(r>45)&(r<130)&(r>g*1.25)&(g<85)&~skin
    if hair.sum()>30: k[hair]=np.clip((np.float32(TONE[who])+4)/(np.median(c[hair],0)+4),.4,2.2)
    return c*cv2.GaussianBlur(k.astype(np.float32),(0,0),.8)
def cool(c): # the warm white of the painting becomes the neutral one of the game
    g=c.mean(2,keepdims=True); sp=c.max(2,keepdims=True)-c.min(2,keepdims=True); k=np.clip((62-sp)/24,0,1)*np.clip((g-60)/50,0,1); return c+(np.clip(g*1.05,0,250)*np.array([1,1,1.012],np.float32)-c)*k
def whole(q,s,W,H):
    """The body like those of the other clothes: plain areas, few folds as lines of ink. The face as fine as the other heads."""
    al=q[...,3:]/255; c=np.where(al>.02,q[...,:3]/np.maximum(al,.02),24).astype(np.float32); c=cool(c); c=tone(c,al[...,0],NOW)
    def small(c,part,sharp):
        f=np.dstack([c*al,al*255]).astype(np.float32); f=cv2.resize(f,(round(W*part),round(H*part)),interpolation=cv2.INTER_AREA); f=cv2.resize(f,(W,H),interpolation=cv2.INTER_CUBIC); f=f+(f-cv2.GaussianBlur(f,(0,0),1.1))*sharp; fa=np.clip(f[...,3:]/255,0,1); return np.clip(f[...,:3]/np.maximum(fa,.02),0,255),fa
    # fine lines go, only the strong and long ones stay
    k=max(2,round(.6/s)); e=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k+1,2*k+1)); shut=cv2.morphologyEx(c,cv2.MORPH_CLOSE,e); hat=(shut-c).min(2); m=(hat>LINE).astype(np.uint8); n,l,st,_=cv2.connectedComponentsWithStats(m); keep=np.maximum(st[:,2],st[:,3])>LONG/s/4; keep[0]=False
    ink=cv2.GaussianBlur(cv2.dilate(keep[l].astype(np.float32),np.ones((3,3))),(0,0),1.2)[...,None]; g=np.median(shut,2) if False else shut
    flat=np.dstack([cv2.medianBlur(np.clip(g[...,i],0,255).astype(np.uint8),2*k+1) for i in range(3)]).astype(np.float32); flat=cv2.bilateralFilter(flat,0,22,max(1.5,.5/s)); edge=cv2.erode(al,np.ones((3,3)))[...,None]>.98
    vivid=(((c.max(2)-c.min(2))>85)&(c.max(2)>120)).astype(np.uint8); vivid=cv2.morphologyEx(vivid,cv2.MORPH_CLOSE,e); vivid=cv2.morphologyEx(vivid,cv2.MORPH_OPEN,np.ones((3,3))); ink=np.maximum(ink,cv2.GaussianBlur(vivid.astype(np.float32),(0,0),1.0)[...,None]*1.3)
    yy=np.arange(q.shape[0])[:,None,None]/q.shape[0]; ink=ink*(1-.75*np.clip((yy-.17)/.02,0,1)*np.clip((.275-yy)/.02,0,1)*(1-np.clip(vivid[...,None],0,1))) # no black lines on the collar
    c2=np.where(edge,flat+(c*.94-flat)*np.clip(ink,0,1),c); body,A=small(c2,BODY,.75); head,_=small(c,.8,.7)
    y=np.arange(H)[:,None,None]; t=np.clip((H*HEAD-y)/(H*.03),0,1); o=body+(head-body)*t; A=np.clip((cv2.GaussianBlur(A,(0,0),.8)[...,None]-.5)*1.5+.5,0,1); return np.dstack([np.clip(o,0,255)*A,A*255]).astype(np.float32)
LINE,LONG,BODY=70,26,.62
HEAD=.212
NOW='low'
def sprite(who,v,st,k):
    global NOW
    NOW=who
    if (who,v,st,k) in cache: return cache[who,v,st,k]
    pose=v[0]=='P'; q=S['pose',int(v[1]),0] if pose else S[who,V[v.upper()],st]; s=.475*k*(1.13 if pose else 1); h,w=q.shape[:2]; o=whole(q.astype(np.float32),s/4,round(w*s*1.2*1.07),round(h*s)); o=o[:,::-1].copy() if v.islower() else o; cache[who,v,st,k]=o; return o
def frames():
    n={}
    for f in F:
        c,l,t,px,on=f[:5]; i=n.get(c,0); n[c]=i+1
        if c not in MAP or i not in MAP[c][1]: continue
        lab=cv2.connectedComponentsWithStats(cv2.dilate(on.astype(np.uint8),np.ones((3,3),np.uint8)))
        ys,xs=np.where(on); x0,x1,y0,y1=xs.min(),xs.max()+1,ys.min(),ys.max()+1; m=on.copy(); L=lab[1]; big=1+lab[2][1:,4].argmax(); m&=L==big
        yield c,i,l+x0-500,t+y0-340,on[y0:y1,x0:x1],px[y0:y1,x0:x1],m[y0:y1,x0:x1]
def fit(m,a): # where the painted one covers the old one best: offset of its top left in game pixels
    b=cv2.resize(a,(max(1,round(a.shape[1]/4)),max(1,round(a.shape[0]/4))),interpolation=cv2.INTER_AREA)/255; h,w=m.shape; P=np.pad(m.astype(np.float32),14); r=cv2.matchTemplate(P,b.astype(np.float32),cv2.TM_CCORR); _,v,_,(x,y)=cv2.minMaxLoc(r); return x-14,y-14,2*v/(m.sum()+b.sum())
if __name__=='__main__':
    E=[];P={}
    for c,i,x,y,on,px,m in frames():
        who,mp=MAP[c]; v=mp[i]; a=sprite(who,v,0,SIZE.get(c,1)); ox,oy,q=fit(m,a[...,3]); E.append([c,i,v,x,y,on,px,x+ox,y+oy,q]); P.setdefault((c,v),[]).append((x+ox,y+oy))
    for e in E:
        ps=np.array(P[e[0],e[2]]); 
        if e[2][0]!='P' : e[7],e[8]=np.median(ps,0)      # the same place for the same view, or he trembles
    print('worst fits',sorted((round(e[9],2),e[0],e[1],e[2]) for e in E)[:12]); pickle.dump(E,open('entries.pkl','wb'))
    ids={}; art=[]
    for e in E:
        c,v=e[0],e[2]; who=MAP[c][0]; kk=(who if v[0]!='P' else 'pose',v,SIZE.get(c,1))
        if kk not in ids:
            ids[kk]=len(art); states=3 if v.upper() in('F','A','S') else 1; pics=[np.round(sprite(who,v,s,SIZE.get(c,1))).astype(np.uint8) for s in range(states)]; h,w=pics[0].shape[:2]
            base=pics[0].astype(np.int16); q=(base>>2<<2); d=[np.diff(q,axis=1,prepend=0)&255]+[((p.astype(np.int16)>>2<<2)-q)&255 for p in pics[1:]]
            z=zlib.compress(b''.join(x.astype(np.uint8).transpose(2,0,1).tobytes() for x in d),9); art.append(struct.pack('<4I',w,h,states,len(z))+z)
        e.append(ids[kk])
    out=b'DRSU'+struct.pack('<I',len(art))+b''.join(art)+struct.pack('<I',len(E))
    for c,i,v,x,y,on,px,ax,ay,q,a in E: h,w=on.shape; z=np.packbits(on,axis=None).tobytes(); out+=struct.pack('<6i2f',c,w,h,x,y,a,ax,ay)+struct.pack('<I',len(z))+z
    open(sys.argv[1],'wb').write(out); print(len(art),'pictures',len(E),'poses',len(out)//1024,'KB')
