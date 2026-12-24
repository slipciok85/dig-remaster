# The special scenes, by hand: who shows which drawing, where, and how much of him the place hides. Run inside of pack2.py.
_SC={}; SCENE_KEEP={}
def clsof(f,box=None):
    o=np.where(f[4]&FOLK[f[3]],CLASS[f[3]],0)
    if box=='big': m_=cv2.dilate((o>0).astype(np.uint8),np.ones((3,3))); n_,l,st,_=cv2.connectedComponentsWithStats(m_,connectivity=8); return np.where(l==1+st[1:,4].argmax(),o,0)
    if box: yy,xx=np.mgrid[0:o.shape[0],0:o.shape[1]]; X=xx+f[1]-500; Y=yy+f[2]-340; o=np.where((X>=box[0])&(X<=box[1])&(Y>=box[2])&(Y<=box[3]),o,0)
    return o
SPOT={('low',104):(134,64),('low',5001):(63,2)} # where the head is, if it is hard to see
def head_(t,who,z=1): # middle and top of the head in a map of colours, 1 / z lines
    cl={'low':(5,),'mag':(5,4),'brink':(1,8)}[who]; n_,l,st,_=cv2.connectedComponentsWithStats(np.isin(t,cl).astype(np.uint8),connectivity=8); best=None
    for j in range(1,n_):
        x,y,w,h,a=st[j]
        if w>19*z or a<(9 if who=='low' else 14)*z*z: continue
        s=a-(y/z)*(1.2 if who!='brink' else 1.0)
        if best is None or s>best[0]: best=(s,x+w/2,y)
    return best and best[1:]
def dive(up): # flying to the right, hands first, so many degrees up
    k=3090+up
    if ('low',k) not in EXTRA:
        q=plain('low',28,True)[0]; h,w=q.shape[:2]; n_=int(np.hypot(h,w))+8; M=cv2.getRotationMatrix2D((w/2,h/2),up-23,1); M[:,2]+=[(n_-w)/2,(n_-h)/2]; o=cv2.warpAffine(q,M,(n_,n_),flags=cv2.INTER_AREA); ys,xs=np.where(o[...,3]>3); EXTRA['low',k]=[o[ys.min():ys.max()+1,xs.min():xs.max()+1]]
    return k
def edge(c,frames,box=None): # how far down something of him is seen, for every column
    P={}
    for i in frames:
        f=F[c][i]; o=clsof(f,box)>0
        for x in np.where(o.any(0))[0]: y=np.where(o[:,x])[0].max()+1+f[2]-340; X=int(x+f[1]-500); P[X]=max(P.get(X,-999),y)
    xs=sorted(P); a=np.arange(xs[0],xs[-1]+1); v=np.interp(a,xs,[P[x] for x in xs]); v=np.convolve(np.pad(v,1,mode='edge'),[.25,.5,.25],'valid'); return a[0],v
BEHIND={}
def clipped(who,k,m,z,px,py,e): # that much of the drawing is left over the edge
    key=(who,k,m,z,px,py,e[0],e[1].tobytes())
    if key not in _SC: j=4000+len(_SC); _SC[key]=j; BEHIND[who,j]=(k,m,z,px,py,e)
    return who,_SC[key],False,1,0,px,py
def behindart(who,j): # the number of the drawing and the line where it ends, column by column
    k,m,z,px,py,e=BEHIND[who,j]; part(who,k,False,1,0,0,0); a,b,W=aid[who,k]; n_=struct.unpack('<4I',arts[a][:16]); w,h=max(1,round((b[1]-b[0])*z)),max(1,round((b[3]-b[2])*z)); ox=(W-b[1] if m else b[0])*z/4; oy=b[2]*z/4
    X=px+ox+(np.arange(w)+.5)/4-.5; L=(np.interp(X,e[0]+np.arange(len(e[1])),e[1])+.4-py-oy)*4; d=struct.pack('<2I',a,int(m))+np.clip(np.round(L*16),-32768,32767).astype('<i2').tobytes(); arts.append(struct.pack('<4I',w,h,n_[2]|16,len(d))+d); return len(arts)-1,ox,oy
def put(f,who,k,m,z,how,box=None,e=None,dx=0,dy=0,sides=False,free=None): # how: H by the head, F by legs and feet, or two letters: l r c and t b
    q=scaled(sprite(who,k,m)[0],z); t=tones(q); o=clsof(f,box)
    if how=='F': x,b=legs(t); X,B=legs(o); px,py=X-x/4,B-b/4
    else:
        ys,xs=np.where(o>0); a=q[...,3]>60; v,u=np.where(a); hh_=None
        if how=='H':
            p=head_(o,who); s_=head_(t,who,4*z)
            if (who,k) in SPOT: u_,v_=SPOT[who,k]; s_=((q.shape[1]/z-u_ if m else u_)*z,v_*z)
            if p and s_: px,py=p[0]-s_[0]/4,p[1]-s_[1]/4
            else: how='ct'
        if how!='H': px={'l':xs.min()-u.min()/4,'r':xs.max()+1-(u.max()+1)/4,'c':(xs.min()+xs.max()+1)/2-(u.min()+u.max()+1)/8}[how[0]]; py={'t':ys.min()-v.min()/4,'b':ys.max()+1-(v.max()+1)/4,'m':(ys.min()+ys.max()+1)/2-(v.min()+v.max()+1)/8}[how[1]]
    px+=f[1]-500+dx; py+=f[2]-340+dy
    if e is not None and (sides or free):
        a_=np.arange(int(px)-3,int(px+q.shape[1]/4)+4); v_=np.interp(a_,e[0]+np.arange(len(e[1])),e[1])
        if sides: d_=np.maximum(np.maximum(e[0]-a_,a_-(e[0]+len(e[1])-1)),0); v_=v_-d_*2.2 # a slope, not a cut
        if isinstance(free,int): free=(px-2,px+free/4)
        if free: v_[(a_>=free[0])&(a_<=free[1])]=e[1].max() # as deep as the rest, or his legs come out of the rock
        e=(int(a_[0]),v_)
    if e is not None: return clipped(who,k,m,z,round(px),round(py),e)
    return who,k,m,z,0,px,py
def ranges(s): return [i for q in s.split(',') for a,b in [q.split('-') if '-' in q else (q,q)] for i in range(int(a),int(b)+1)]
S_={} # (costume, picture) -> what to do
def rule(c,s,fn):
    for i in ranges(s): S_[c,i]=fn
def one(who,k,m,z,how,e=None,**kw): return lambda c,i,f:[put(f,who,k,m,z,how,e=edge(c,[i]) if e=='own' else edge(c,ranges(e)) if e else None,**kw)]
# 34: up over the edge of the pit
rule(34,'1-4,31,32',one('low',100,False,1,'H','own')); rule(34,'5-10,33',one('low',100,False,1,'H','own',dy=0)); rule(34,'11-13',one('low',101,False,1,'H','own')); rule(34,'14-30,34-36',one('low',21,False,1,'lb')); rule(34,'37,38',one('low',55,False,1,'lb')); rule(34,'0,39-41',one('low',65,False,1,'F'))
# 114, 104: down into the hole
rule(114,'0,11,12',one('low',10,False,1,'H','own')); rule(114,'9,10',one('low',10,False,1,'H','own')); rule(114,'1-8',one('low',102,False,1,'H','own'))
W104=[65,65,65,66,67,85,86,81,82,83,84,64,64,86,87,88,86,85,86,66,86,85,87,86,85,86,10,10,102]
W104[11:16]=[138,137,138,137,138]
for i_,k_ in enumerate(W104): rule(104,str(i_),one('low',102 if i_==0 else k_,k_ not in(64,80,81,82,83,84,10,102,137,138),1,'H' if i_>=16 or i_==0 else 'F','own' if i_>=16 or i_==0 else None))
# 172: the slab, moved with the shovel
def slab(k): return lambda c,i,f:keepslab(c,i,f) or [put(f,'low',k,False,1,'H',box=(236,320,-200,200),e=edge(c,[i],(246 if k!=65 else 236,320,-200,200)),free=146 if k==103 else 108 if k==104 else None)]
def keepslab(c,i,f): xx=np.arange(f[4].shape[1])[None]+f[1]-500; RESTX[c,i]=f[4]&~FOLK[f[3]]&(xx<236)
rule(172,'0-2,35-39,61-71',slab(65)); rule(172,'3-14,24-34,40,49',slab(103)); rule(172,'15-23,41-48,55-60',slab(104)); rule(172,'50-54',slab(103))
# 231: over the parapet
rule(231,'0-4,16,19-21',one('low',10,False,1,'H','own'))
def reach(k=5001):
    if ('low',k) not in EXTRA:
        o=[]
        for q in plain('low',105,False):
            q=q.copy(); t=tones(q); y=np.arange(q.shape[0])[:,None]; keep=np.isin(t,(1,2))|(t==5)&(y<70)|(y<62); keep&=~((t==2)&(y>118)); n_,l,st,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(keep.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3))),connectivity=4); keep=cv2.dilate(np.isin(l,[j for j in range(1,n_) if st[j,4]>260]).astype(np.uint8),np.ones((5,5)))>0; q=np.round(q*cv2.GaussianBlur(keep.astype(np.float32),(0,0),.7)[...,None]).astype(np.uint8); o.append(q)
        EXTRA['low',k]=o
    return k
def overwall(c,i,f): return [put(f,'low',reach(),True,1,'H')]
rule(231,'5-15,17,18',overwall)
rule(232,'0-2,36-39',one('brink',55,True,1,'H','own')); rule(232,'3-5,30-35',one('brink',92,False,1,'H','own')); rule(232,'6-12,16-19,25-27',one('brink',90,False,1,'H','own')); rule(232,'13-15,20-24,28,29',one('brink',91,False,1,'H','own'))
for c_ in(308,313): rule(c_,'0-10' if c_==308 else '0-7',one('brink',96,False,1,'H','own'))
# Low and Maggie, who lies there
def lies(c,f,z): o=clsof(f); ys,xs=np.where(o>0); return ('mag',900,False,z,0,xs.max()+1+f[1]-500-43.5*z,ys.max()+1+f[2]-340-20.5*z+.4)
def pair(k,m,z,how,zm,**kw): return lambda c,i,f:[put(f,'low',k,m,z,how,**kw),lies(c,f,zm)]
rule(199,'0-10,16,25-37',pair(10,False,.7,'H',.8)); rule(199,'11,12',pair(55,True,.7,'H',.8)); rule(199,'13-15',pair(21,True,.7,'H',.8)); rule(199,'17',pair(65,True,.7,'H',.8)); rule(199,'18,21,24',pair(81,False,.7,'H',.8)); rule(199,'19,22',pair(82,False,.7,'H',.8)); rule(199,'20,23',pair(84,False,.7,'H',.8))
rule(189,'0-24',pair(21,True,.7,'H',.8)); rule(189,'25-30',pair(55,True,.7,'H',.8)); rule(189,'31-38',pair(10,False,.7,'H',.8))
# 151: on one knee, hands before him
rule(151,'2-39',one('low',22,False,1,'rb')); rule(151,'0',one('low',60,True,1,'F')); rule(151,'1',one('low',80,True,1,'F'))
# leaps
def leap(c,o_,z):
    rule(c,f'{o_},{o_+1}',one('low',65,True,z,'F')); rule(c,f'{o_+2}-{o_+9}',one('low',106,False,z,'cb'))
    for j,a in((10,45),(11,34),(12,14),(13,2),(14,-5),(15,-13),(16,-22)): S_[c,o_+j]=lambda c,i,f,a=a:[put(f,'low',dive(a),False,z,'cm',box='big')]
def far(f): o=clsof(f,'big'); ys,xs=np.where(o>0); return round(float(np.clip(np.hypot(np.ptp(xs),np.ptp(ys))/90,.34,.8))*20)/20
leap(99,0,.92); leap(117,0,.74); leap(117,23,.74)
for j_ in(17,18,40,41): S_.pop((117,j_),None)
rule(171,'0,1',one('low',60,False,.82,'F')); rule(171,'2,3',one('low',62,False,.82,'F')); rule(171,'4-10',one('low',107,False,.82,'cb'))
for j_,a_ in((11,65),(12,48),(13,32),(14,28),(15,8),(16,-4),(17,-14),(18,-28),(19,-38),(20,-52),(21,-68),(22,-80),(23,-84),(24,-84),(25,-86),(26,-86)): S_[171,j_]=lambda c,i,f,a=a_:[put(f,'low',dive(a),False,far(f),'cm',box='big')]
for j_ in range(27,33): S_[171,j_]=lambda c,i,f:[put(f,'low',dive(-86),False,.42,'ct',box='big',e=edge(c,[i]))]
rule(170,'0,1',one('low',60,False,.82,'F')); rule(170,'2,3',one('low',62,False,.82,'F')); rule(170,'4-8',one('low',107,False,.82,'cb')); rule(170,'39,40',one('low',21,False,.7,'cb')); rule(170,'41,42',one('low',55,False,.7,'F')); rule(170,'43,44',one('low',65,False,.7,'F'))
# 100: out of the water
def wetrest(fn): return lambda c,i,f:RESTX.__setitem__((c,i),f[4]&~FOLK[f[3]]) or fn(c,i,f)
rule(100,'2-10,57-65',wetrest(one('low',100,False,1,'H','own'))); rule(100,'11-23,66,67',wetrest(one('low',101,False,1,'H','own'))); rule(100,'24-27,68',one('low',23,False,1,'lb')); rule(100,'28-38,69-78',one('low',21,False,1,'cb')); rule(100,'39,40,79,80',one('low',55,False,1,'cb'))
# Brink
rule(60,'0-12',lambda c,i,f:[at('mag',22,True,1,144,125),at('brink',26,True,1,176,134)]); rule(60,'13',lambda c,i,f:[at('mag',20,True,1,147,123),at('brink',26,True,1,176,134)]); rule(60,'14-16',lambda c,i,f:[put(f,'mag',55,True,1,'H'),at('brink',26,True,1,176,134)])
rule(67,'0-3,26-31',one('brink',26,True,1,'lb')); rule(67,'4-9,32-39',one('brink',93,True,1,'lb')); rule(67,'10-14',one('brink',97,False,1,'cb')); rule(67,'15-20',one('brink',92,False,1,'cb')); rule(67,'21-25',one('brink',55,True,1,'F'))
for c_,a_,b_,s_ in((312,'4-25','','0-3'),(310,'4-22','','0-3')): rule(c_,s_,one('brink',55,True,1,'F')); rule(c_,a_,one('brink',97,False,1,'lb')); rule(c_,b_,one('brink',95,False,1,'lb')) if b_ else None
rule(307,'0,1',one('brink',55,False,1,'F')); rule(307,'2',one('brink',92,True,1,'cb')); rule(307,'3-15',one('brink',97,True,1,'cb'))
rule(126,'0,1',one('brink',55,True,1,'H','own')); rule(126,'2,45,46',one('brink',92,True,1,'H','own')); rule(126,'16-34',one('brink',94,False,1,'rb')); 
def flat(c,i,f): # Low's back behind the rim
    n_,l,st,_=cv2.connectedComponentsWithStats(((clsof(f)==2)).astype(np.uint8),connectivity=8); r=np.zeros(f[4].shape,bool)
    for j in range(1,n_):
        if st[j,3]<=8 and st[j,2]>=14: r|=l==j
    RESTX[c,i]=r
def besides(k,m,how): return lambda c,i,f:flat(c,i,f) or [put(f,'brink',k,m,1,how,box='big')]
rule(126,'35,36',besides(92,False,'cb'))
for j_,k_ in((37,32),(38,30),(39,30),(40,31),(41,52),(42,51),(43,52)): rule(126,str(j_),besides(k_,k_<50,'cb'))
rule(126,'73-80',one('low',109,False,1,'rb','own',sides=True)); rule(126,'81-85',one('low',21,True,1,'H','own')); rule(126,'86',one('low',55,True,1,'H','own')); rule(126,'87-93',one('low',65,True,1,'H','own'))
def withmag(c,i,f):
    o=R[c].get(i,[]); mg=[(p[0],p[1],p[2],p[6],p[7],p[3],p[4]) for p in o if p[0]=='mag']; X=mg[0][5]+500-f[1] if mg else 999; bx=(-500,(mg[0][5]+2) if mg else 500,-500,500); cl=clsof(f,bx); navy=(cl==2).sum()
    a=[]
    if navy>45 and 50<=i<=58: a.append(put(f,'low',109,False,1,'rb',box=bx))
    if (np.isin(cl,(6,))).sum()>40: a.append(put(f,'brink',94,False,1,'H',box=bx))
    return mg+a
rule(126,'3-14,50-67',withmag)
# 230: Brink helps him through the wall
def through(c,i,f):
    RESTX[c,i]=f[4]&~FOLK[f[3]]; e=edge(c,[i]); lo=put(f,'low',10,False,1,'H',e=e); return [lo,put(f,'brink',92 if i<23 else 55,i>=23,1,'H',e=edge(c,ranges('10-24')) if i<10 else None)]
rule(230,'4-26',through)
# 203: up the rock and behind it
for j_,k_ in((0,0),(1,3),(2,1),(15,31),(16,2),(17,34),(18,3),(19,0),(20,1),(21,31),(22,33)): rule(203,str(j_),one('low',k_,True,.84,'H'))
rule(203,'3-14,23-28',one('low',10,False,1,'H','own')); rule(203,'0-2,17-21',one('low',124,True,1,'H')); rule(203,'15,16,22,23',one('low',125,True,1,'H')); rule(203,'3-6,25-28',one('low',102,False,1,'H','own'))
# more than one of them: everybody by his own head
def heads(f):
    P={}
    for h in f[5]:
        w=person(h[0])
        if w in('low','brink','mag') and w not in P: lo=np.asarray(IL[h[0]][1]).reshape(BH,BW); lo=lo if h[3]>0 else lo[:,::-1]; ys,xs=np.where((lo>0)&(lo<255)); P[w]=((h[1] if h[3]>0 else h[1]-BW+1)+np.median(xs)-500,h[2]+ys.min()-340)
    return P
def byhead(f,who,k,m,z=1,p=None):
    q=scaled(sprite(who,k,m)[0],z); s_=head_(tones(q),who,4*z); p=p or heads(f).get(who)
    if p is None: h=head_(clsof(f),who); p=(h[0]+f[1]-500,h[1]+f[2]-340) if h else None
    if p is None or s_ is None: return None
    if (who,k) in SPOT: u_,v_=SPOT[who,k]; s_=((q.shape[1]/z-u_ if m else u_)*z,v_*z)
    return who,k,m,z,0,p[0]-s_[0]/4,p[1]-s_[1]/4
CREW={}
def crew(c,who,t,z=1):
    for q in t.split():
        r,k=q.split(':')
        for i in ranges(r): CREW.setdefault((c,i),[]).append((who,int(k.rstrip('m')),k.endswith('m'),z)); S_[c,i]=together
def together(c,i,f): RESTX[c,i]=f[4]&~FOLK[f[3]]; o=[byhead(f,*q) for q in CREW[c,i]]; o=[q for q in o if q]; return o or None
crew(164,'low','0:60 1,2,4,5,6:64 3:60 7,8:123 9-13:54 14,15:55m 16:130m 17:4m 18-21:65m 22-33:74m 34:65m 35:64 36,37:123 38-41:54 42-44:55m 45:130m 46,47:4m 48-51:65m 52-62:74m 63-75:65m')
crew(164,'mag','3-6:50 7-19:15 20:91 21-31:90 32-34:91 50:15 51:91 52-62:90 63:91 64-66:50 67:4m 68:31m 69:30m 70:34m 71:31m 72:4m 73-75:55m')
crew(174,'low','0,1,15-18:65m 2-9:71m 10-14:57m 19-21:74m 22,23:69m 24,25:71m 26,27:57m 28:34m 29:30m 30:31m 31-33:32m 34-43:57m')
crew(174,'brink','8-11,26-40:54 12-14,41-43:50')
crew(262,'low','0,4,15-25:65m 1:60 2,3:64 5,6:125m 7-11:124m 12-14:125m')
crew(262,'mag','0,4:55m 1-3:50 5-8:10 9-14:93m 15-21:10 22-25:55')
# 204: Maggie runs away and jumps, he comes after her
def away(c,i,f):
    o=f[4]&FOLK[f[3]]; RESTX[c,i]=np.zeros_like(o); hd=heads(f).get('low'); n_,l,st,_=cv2.connectedComponentsWithStats(cv2.dilate(o.astype(np.uint8),np.ones((3,3))),connectivity=8); out=[]
    js=[j for j in range(1,n_) if st[j,4]>60]
    if i>=9: a=min(js,key=lambda j:st[j,0]); js=[j for j in js if j!=a]; k=[66,67,68,67][i%4] if i<18 else [42,43,40,41,42,43,40,41,42,43,40,41,42][i-18]; q=byhead(f,'low',k,i<18,1,hd or (st[a,0]+st[a,2]*.55+f[1]-500,st[a,1]+f[2]-340)); out.append(q)
    if js:
        j=max(js,key=lambda j:st[j,4]); x=st[j,0]+st[j,2]/2+f[1]-500; y=st[j,1]+st[j,3]+f[2]-340
        k,m,z=([(41,0),(57,1),(58,1),0,(42,0),(57,1),(58,1),(40,0),(41,1)][i]+(1,)) if i<9 else ([57,58,56,57][i%4],True,1) if i<18 else (92,True,1) if i<20 else (93,True,1) if i<25 else (93,True,(.95,.85,.7,.5,.32)[i-25]) if i<30 else (0,0,0)
        if z: out.append(at('mag',k,bool(m),z,x,y))
    return out
rule(204,'0-2,4-30',away); rule(204,'3',one('low',10,False,1,'H','own'))
# 105: in the water, the beast in front of him
def soaked(c,i,f):
    g=F[105][0]; ys,xs=np.where(g[4]); b=(xs.min()+g[1]-500,xs.max()+g[1]-500,ys.min()+g[2]-340,ys.max()+g[2]-340); yy,xx=np.mgrid[0:f[4].shape[0],0:f[4].shape[1]]; X=xx+f[1]-500; Y=yy+f[2]-340
    RESTX[c,i]=f[4]&~((X>=b[0])&(X<=b[1])&(Y>=b[2])&(Y<=b[3])&FOLK[f[3]]); p=head_(clsof(g),'low'); q=scaled(sprite('low',10,False)[0],1); s_=head_(tones(q),'low',4); px,py=p[0]+g[1]-500-s_[0]/4,p[1]+g[2]-340-s_[1]/4
    return [clipped('low',10,False,1,round(px),round(py),(b[0]-20,np.full(b[1]-b[0]+40,b[3]+1.)))]
rule(105,'0-8',soaked)
rule(197,'0,1',lambda c,i,f:[put(f,'low',15,False,.5,'cb',dy=9)]); rule(197,'2-6',one('low',15,False,.5,'cb'))
rule(126,'44',besides(53,False,'cb'))
crew(190,'low','0-11:65m 12:4m 13:31m 14:32m 15:30m 16:32m 17:4m 18:61 19:16 20,21:16m 22:49 23:45 24:16 25:49 26:45 27:16 28:49 29:16m 30:49m 31:45m 32:16m 33:49m',.65)
crew(190,'mag','0-2:22m 3-7:94m 8-10:97 11:98 12-16:97m 17-22:93',.65)
def pits(c,s,k,m,e='own'): rule(c,s,one('low',k,m,1,'H',e))
pits(107,'29-32',4,True); pits(107,'33-37',65,True); pits(107,'38-41',10,False)
rule(107,'3',one('low',102,False,1,'H','own'))
def scene(c,i,f):
    fn=S_.get((c,i))
    return None if fn is None else fn(c,i,f)
# 58: Brink in the pit, and the two who climb down to him. Whoever comes in from above is only seen below the rim.
def topcut(who,k,m,z,x,y,top): # nothing of him above that line
    b=box(who,k,m,z); hid=top-(y-b[3]+b[2])
    if hid<=0: return at(who,k,m,z,x,y)
    q=sprite(who,k,m)[0]; ys=np.where((q[...,3]>60).any(1))[0]; r=ys.min()+int(round(hid*4/z)); j=6000+len(EXTRA); key=('cut',who,k,m,r)
    if key not in _SC: _SC[key]=j; EXTRA[who,j]=[q[r:].copy()]
    xs=np.where((q[...,3]>60).any(0))[0]; return who,_SC[key],False,z,0,x-(xs.min()+xs.max()+1)/8*z,y-(ys.max()+1-r)/4*z
_ST=[(16,0),(16,0),(123,0),(123,0),(45,1),(45,1),(123,1),(123,1)]
L58={i:_ST[i%8] for i in range(2,26)}; L58.update({26:(125,1),27:(55,1),28:(130,1),29:(130,1),30:(55,1),31:(21,1),32:(53,0),33:(53,0),34:(53,0),35:(125,0),36:(137,1),37:(55,0),65:(131,0),66:(130,0),67:(130,0),68:(74,0),69:(74,0)})
L58.update({i:(23 if 48<=i<=53 or 57<=i<=62 else 132,0) for i in range(38,65)}); L58.update({i:(65,0) for i in(70,71,72)})
X58={2:(181,35),3:(181,42),4:(180,52),5:(178,55),6:(175,57),7:(175,58),8:(177,60),9:(175,61),10:(174,62),11:(173,64),12:(172,65),13:(176,65),14:(178,71),15:(178,72),16:(178,76),17:(178,80),18:(177,87),19:(177,87),20:(177,87),21:(178,87),22:(177,87),23:(178,89),24:(180,92),25:(186,105),26:(198,107),27:(215,119),28:(217,119),29:(218,119),30:(219,119),31:(219,119),32:(222,120),33:(222,120),34:(222,120),35:(221,120),36:(218,121),37:(214,126),65:(217,131),66:(218,131)}
M58={**{i:(42 if i%4<2 else 41,0) for i in range(26,36)},**{i:(35,0) if i%8<4 else (41,0) for i in range(36,55)},55:(94,0),56:(94,0),57:(94,0),**{i:(38,0) for i in range(58,62)},**{i:(22,1) for i in range(62,73)}}
Y58={26:(153,35),27:(151,36),28:(152,42),29:(152,52),30:(154,60),31:(155,59),32:(158,59),33:(158,60),34:(158,60),35:(158,61),36:(161,66),37:(162,77),38:(163,79),39:(164,81),40:(166,81),41:(166,82),42:(166,82),43:(166,83),44:(165,89),45:(165,90),46:(164,93),47:(164,96),48:(164,96),49:(163,96),50:(162,109),51:(162,110),52:(162,113),53:(160,113),54:(160,113),55:(160,113),56:(158,114),57:(155,116),58:(152,118),59:(149,120),60:(147,122),61:(146,123)}
def pit(c,i,f):
    RESTX[c,i]=f[4]&~FOLK[f[3]]; o=[at('brink',26,True,1,176,134)]
    if i in M58: k,m=M58[i]; x,y=Y58.get(i,(144,125)); o.insert(0,topcut('mag',k,bool(m),1 if i>61 else .9,x,y,21))
    if i in L58: k,m=L58[i]; x,y=X58.get(i,(212,131)); o.append(topcut('low',k,bool(m),.94,x,y,21))
    return o
rule(58,'0-72',pit)
# 117: he is in the water: what splashes stays, he does not
def under(c,i,f): return []
rule(117,'18-22,40-44',under)
for j_ in(17,39): S_[117,j_]=lambda c,i,f:[put(f,'low',dive(-24),False,.74,'cm',box='big')]

# 172: the head of the one with the shovel on his shoulder is the top of the drawing
_q=tones(sprite('low',103,False)[0]); _x=np.where(_q[:36]==5)[1]; SPOT['low',103]=(float(np.median(_x)),float(np.where(_q>0)[0].min()))
# 204: he comes after her, seen from the front
_away=away
def after(c,i,f):
    o=_away(c,i,f)
    if i<18: return o
    hd=heads(f).get('low'); k=[42,43,40,41][i%4]; a=f[4]&FOLK[f[3]]; y=(hd[1] if hd else np.where(a)[0].min()+f[2]-340); x=hd[0] if hd else 160+(i-18)*2; b=box('low',k,False,.88); lo=('low',k,False,.88,0,x-(b[0]+b[1])/2,y-b[2])
    return [q for q in o if q[0]!='low']+[lo]
rule(204,'18-30',after)
# 126: Brink runs off with the crystals pressed to his belly
for j_,k_,m_ in((35,119,0),(36,119,0),(37,119,0),(38,84,0),(39,119,0),(40,84,0),(41,119,1),(42,119,1),(43,99,0),(44,99,0)): S_[126,j_]=lambda c,i,f,k=k_,m=bool(m_):flat(c,i,f) or [put(f,'brink',k,m,.9,'cb',box='big')]
# 230: Brink kneels before him and helps him through the wall. Left of the opening is rock.
OPEN230=(-150,np.where(np.arange(-150,-30)<-105,-300.,60.)); INORDER={230}
def through2(c,i,f):
    RESTX[c,i]=f[4]&~FOLK[f[3]]; hx,hy=heads(f).get('brink',(-85,-33)); b=box('low',10,False,1); X=-88 if i>=10 else -99+(i-4)*1.8
    lo=clipped('low',10,False,1,round(X-(b[0]+b[1])/2),round((-54 if i>15 else -52)-b[2]),OPEN230); k,m=(22,True) if i<21 else (84,True) if i<23 else (55,True); q=byhead(f,'brink',k,m,1,(hx,hy)); b=box('brink',k,m,1); y=11-b[3] if k!=22 else min(q[6],12-b[3])
    return [lo,clipped('brink',k,m,1,round(q[5]),round(y),OPEN230)]
rule(230,'4-26',through2)
# 67: Brink wakes up
rule(67,'10-14',one('brink',38,False,1,'cb')); rule(67,'15,16',one('brink',38,True,1,'cb')); rule(67,'17,18',one('brink',84,True,1,'cb')); rule(67,'19,20',one('brink',92,False,1,'cb'))
# 203: the leg that still hangs over the edge is no part of what is seen of his chest
def chest(k): return lambda c,i,f:[put(f,'low',k,False,1,'H',e=edge(c,[i],'big'))]
rule(203,'7-14,23,24',chest(10)); rule(203,'3-6,25-28',chest(102))
rule(203,'23',one('low',125,True,1,'H')); rule(203,'24',chest(102))
# 203: he hides behind the rock and looks over it, turned to where the beast is. The upper line of the rock is his border
ROCK=(107,np.concatenate([np.full(38,96.),np.full(19,68.),np.interp(np.arange(117,130),[117,122.7,124.7,126.3,129],[68.2,70,75.3,83,94.]),np.full(60,300.)])+7)
def rock(k,m=False,z=1,dx=0): 
    def go(c,i,f): q=put(f,'low',k,m,z,'H'); return [clipped('low',k,m,z,round(q[5])+dx,round(q[6]),ROCK)]
    return go
if 'ROCKTEST' in os.environ: print([(i,edge(203,[i],'big')[0],edge(203,[i],'big')[1].round()[:60:4]) for i in (3,7,11,13,24,28)])
rule(203,'3-9,24-28',rock(135,z=.9)); rule(203,'10-14',rock(65))
