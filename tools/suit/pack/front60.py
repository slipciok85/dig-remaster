# all five views: what of him is before the pack is cut out along his own outline, which is followed through the film
from back60 import *
gw=lambda q:(q[...,:3]@np.float32((.3,.5,.2))+255*(1-q[...,3]/255)).astype(np.float32)
CONT={ # outline, on which side the pack lies (1 or -1)
(0,'l'):([(240.6,116),(240,120.6),(240,139),(243.5,156),(246,167.5),(237.8,174.4),(217.5,181.6),(203.4,189.4),(192.5,198.8)],-1),
(0,'r'):([(382,116),(382.5,120.6),(382.5,139),(379,156),(375.3,167.5),(395.6,173.8),(412.8,181.6),(425.3,189.4),(434,197)],1),
(1,'r'):([(371.5,95),(373.3,97),(382.6,111.9),(388,126.7),(388.5,141.5),(385,154.4),(378.9,165.6),(374,170.4),(384.4,175.6),(399.3,182.2),(414,191.5),(423.3,204.4),(429,219.3),(435.6,236),(439.3,249),(440,258),(441.9,269.3),(440,284),(432.6,299),(428.9,306.3)],1),
(2,'r'):([(300,75.5),(318,80),(330,86.5),(337.4,91.5),(344.8,104.4),(350.4,117.4),(353,134),(352.2,148.9),(348.5,161.9)],1),
(3,'r'):([(292,70.4),(307,74),(325.6,84),(338.5,97),(343,108)],1)}
def region(c,rest): return np.vstack([c,np.array(rest,float)])
def pt(M,P): P=np.array(P,float); return P@M[:,:2].T+M[:,2]
def extend(n,b,x1,lo,hi,right=True,away=2.2,n3=3):
    "the plate: what the figure of the sheet hides is as what is seen beside it. b(y): where he ends, x1: how far"
    o=n.copy(); cs=[]
    for y in range(lo,hi):
        e=b(y)+(away if right else -away); i=int(np.ceil(e)) if right else int(np.floor(e)); c=n[y,i:i+n3].mean(0) if right else n[y,i-n3+1:i+1].mean(0)
        cs.append((y,i,c))
    C=np.array([c for _,_,c in cs]); k=cv2.GaussianBlur(C[:,None].astype(np.float32),(1,0) if False else (1,31),5)[:,0]
    for (y,i,c),d in zip(cs,k):
        if y>188 and hi>250: c=d
        if right: o[y,x1:i]=c
        else: o[y,i+1:x1]=c
    return o
def plate(p,v,n):
    if v==0:
        cl,cr=np.array(CONT[0,'l'][0]),np.array(CONT[0,'r'][0]); bl=[(262,70),(249,84),(241,100),(238.5,120),(238.5,139),(241,155),(243.5,166),(232,173.5),(214,181),(201,189),(190,198)]; br=[(x*-1+624.5,y) for x,y in bl]
        f=lambda B:(lambda y,B=np.array(B):float(np.interp(y,B[:,1],B[:,0])))
        o=n.copy(); o[:,:]=0; a=extend(n,f(bl),312,112,200,right=False,away=3); b=extend(n,f(br),312,112,200,right=True,away=3); yy=np.arange(H)
        for y in range(112,200): x=int(f(bl)(y)-3); o[y,:x]=n[y,:x]; o[y,x:312]=a[y,x:312]; x=int(f(br)(y)+4); o[y,x:]=n[y,x:]; o[y,312:x]=b[y,312:x]
        for y in range(183,240): o[y]=o[182]
        k=toned(key(p,4),tone_of[p,4]); m=poly([(262,148),(262,109),(274,98),(283,97),(283,92),(286,90),(288,74),(294,70.5),(306,70.5),(312,74),(314,90),(317,92),(317,97),(325,98),(338,109),(338,148)],.5); top=cv2.warpAffine(k*m[...,None],np.float32([[1,0,12],[0,1,0]]),(W,H)); return o # box and lamp are always hidden behind his helmet
    ink=np.float32((27,27,31,255))
    def vline(o,x,y0,y1,w=1.9): # a line of ink with soft edges
        for X in range(int(x-w)-1,int(x+w)+2): k=float(np.clip(min(X+.5,x+w/2)-max(X-.5,x-w/2),0,1)); o[y0:y1,X]=o[y0:y1,X]*(1-k)+ink*k
    if v==1:
        E=np.array([(343,73),(351,76.7),(362,85),(373.3,97),(382.6,111.9),(388,126.7),(388.5,141.5),(385,154.4),(379.5,164.5),(375.5,170),(388,176.5),(399.3,182.2),(414,191.5),(423.3,204.4),(429,219.3),(435.6,236),(439.3,249),(440,258),(441.9,269.3),(440,284),(432.6,299),(428.9,306.3),(428.9,312)]); b=lambda y:float(np.interp(y,E[:,1],E[:,0]))
        o=n.copy(); dark=np.float32((62,65,75,255)); X=np.arange(W)
        # the left face of the middle box, whole, in the grey that is seen of it beside his helmet; where it ends and the light face begins is as the sheet has it
        side=np.float32((164,170,182,255)); top=np.median(n[104:107,393:402].reshape(-1,4),0)
        for y in range(101,162): u=np.clip((y-108)/3.5,0,1); o[y,330:392]=top*(1-u)*.5+side*(.5+.5*u) if u<1 else side; o[y,392]=(side+o[y,394])/2 if y<136 else side; o[y,393]=o[y,394] if y<136 else o[y,393]
        for y in range(101,136): # nothing of the helmet is left at the edge of the light face
            for x in (394,395,396):
                if o[y,x,:3].mean()<o[y,398,:3].mean()-22: o[y,x]=o[y,398]
        o[162:311,330:393]=dark
        for y in range(136,311):
            r=n[150:156,393:398].mean(0) if y>150 else n[max(y,146),393:398]
            r1=r if r.ndim==1 else r[-1]; o[y,393:398]=n[y,393:398] if y<150 else np.stack([ink*.9+r1*.1,ink*.25+r1*.75,r1,r1,r1])
        for y in range(178,311): # the side box behind his shoulder: its own grey, and no line of him
            x1=int(b(y)+5.5)
            if x1>398: c=n[y,min(x1+1,443):min(x1+1,443)+4].mean(0); o[y,398:x1]=c
        o[178:311,398:445]=np.where((np.arange(398,445)[None,:,None]<np.array([int(b(y)+5.5) for y in range(178,311)])[:,None,None]),cv2.GaussianBlur(o[178:311,398:445],(1,31),sigmaX=1,sigmaY=6),o[178:311,398:445])
        o[160:162,350:393]=ink; o[:,:349]=0; o[101:311,349]=0; vline(o,349.9,108,311)
        for y in range(100,110): z=350+(109-y); o[y,:z]=0; o[y,z:z+2]=ink
        o[:101]=0; o[100:102,359:406]=ink; l2=toned(key(p,2),tone_of[p,2]); lm=poly([(357.6,121),(357.6,112),(358.2,109),(359.4,97),(362,90),(368,86),(381,86),(387,90),(390,97),(391.5,109),(394,112),(394,118.6),(357.6,118.6)],.4); o=over(o,cv2.warpAffine(l2*lm[...,None],np.float32([[1,0,16.5],[0,1,-17.3]]),(W,H)).clip(0,255)); o[441:]=0; o[311:441,:362]=0
        return o
    if v==2:
        b=lambda y:float(np.interp(y,*EDGE_)); o=extend(n,b,330,118,153,away=2.5)
        for y in range(60,118): o[y,:int(b(y)+2.5) if y>95 else 354]=0
        side=np.median(n[122:148,356:361].reshape(-1,4),0)
        for y in range(118,152): x1=int(b(y)+2.5); X=np.arange(330,x1); k=np.clip((X-(x1-5))/5,0,1)[:,None]; o[y,330:x1]=side*(1-k)+o[y,330:x1]*k
        o[:,:346]=0; face=np.stack([np.median(n[168:182,x],0) for x in range(346,360)])
        for y in range(183,318): o[y,346:360]=face
        for y in range(152,183): o[y,346:360]=n[y,346:360]
        o[117:119,346:358]=ink; o[150:152,346:358]=ink; vline(o,346.4,118,318); o[318:346,:352]=0
        return o
def side_step(p,v): return int(round(float(F[3,v][0,2]-F[p,v][0,2]))) if v<4 else 0
tone_of={}
NEWER=Takes('/dev/shm/t/takes_24.dat')
GLASS={0:(-2,34,60,46),1:(-22,23,46,48),2:(-10,13,40,48)}
def newer(p,v,C,A,t):
    "the clear heads that were drawn since then, where they differ"
    if v not in GLASS: return C,A
    c2,a2=NEWER.draw(NEWER.T[t['id']]); dx,dy,rx,ry=GLASS[v]; C=C.copy(); A=A.copy(); k=0; Y,X=np.mgrid[0:t['h'],0:t['w']].astype(np.float32)
    for i in range(len(C)):
        J=t['J'][i][10]*(NEWER.kx,NEWER.ky); x=J[0]-t['x0']; y=J[1]-t['y0']; s_=(i,slice(max(0,int(y)-34),int(y)+34),slice(max(0,int(x)-34),int(x)+20))
        if np.abs(C[s_].astype(np.float32)-c2[s_].astype(np.float32)).mean()<6: continue
        m=np.clip((1-np.sqrt(((X-x-dx)/rx)**2+((Y-y-dy)/ry)**2))*9,0,1)[...,None]; C[i]=(C[i]*(1-m)+c2[i]*m).round().astype(np.uint8); A[i]=(A[i]*(1-m[...,0])+a2[i]*m[...,0]).round().astype(np.uint8); k+=1
    print('newer heads',p,v,k,flush=True); return C,A
def film(p,v):
    t=s.find(p,0,v)[0]; C,A=newer(p,v,*s.draw(t),t); d=side_step(p,v); O=[prem(q[...,:3],q[...,3]) for q in (place(C[i],A[i],t,ox=300+d) for i in range(len(C)))]
    for u in {v,2,4}:
        if (p,u) not in tone_of: tu=s.find(p,0,u)[0]; cu,au=s.draw(tu,0,1); qu=place(cu[0],au[0],tu); tone_of[p,u]=tone(p,u,key(p,u),prem(qu[...,:3],qu[...,3]))
    return O,cv2.warpAffine(toned(key(p,v),tone_of[p,v]),np.float32([[1,0,d],[0,1,0]]),(W,H))
def outlines(O,v):
    R={}
    if v in (2,3): R['r'],R['rq']=hood(O,v); return R
    if v==1: R['rim']=rim(O)
    for side in ('l','r'):
        if (v,side) not in CONT: continue
        P,sg=CONT[v,side]; g_=None
        kw=dict(clear={(1,'r'):.1,(2,'r'):.12,(3,'r'):.15}.get((v,side),.3),start={(0,'l'):(1,116.),(0,'r'):(1,116.),(1,'r'):(1,95.),(2,'r'):(0,300.),(3,'r'):(0,292.)}.get((v,side)),guess=g_,end={(0,'l'):(0,190.5),(0,'r'):(0,435.),(1,'r'):(1,306.3)}.get((v,side))); R[side],q=CT.follow([gw(o) for o in O],P,sg*(-1 if P[0][1]<P[-1][1] and False else 1)*ORI.get((v,side),1),**kw); R[side+'q']=q
    return R
ORI={}
def orient():
    "the normals must point towards the pack"
    for (v,side),(P,sg) in CONT.items(): N=CT.normals(CT.dense(P),1); ORI[v,side]=1 if np.sign(N[:,0].mean())==sg else -1; ORI[v,side]*=sg
orient()
def hood(O,v):
    "the outline of the helmet in the first drawing, carried on by how the whole helmet moves"
    P,sg=CONT[v,'r']; x0,y0,x1,y1=(204,70,343,186) if v==2 else (186,52,312,186); g=[cv2.copyMakeBorder(cv2.GaussianBlur(greyp(o),(0,0),1.2),60,60,60,60,cv2.BORDER_CONSTANT,value=110) for o in O]; c=CT.dense(P); G0=gw(O[0])
    for k in range(3): c,_=CT.snap(G0,c,sg*ORI[v,'r'],reach=6 if k==0 else 3,clear=.15); c=CT.dense(CT.smooth(c))
    T=g[0][y0+60:y1+60,x0+60:x1+60]; n=len(O); R=[None]*n; Q=np.zeros(n); off=np.array([[1,0,-x0],[0,1,-y0],[0,0,1.]])
    for order in (range(0,n//2+1),range(n-1,n//2,-1)):
        M=np.float32([[1,0,x0+60],[0,1,y0+60]])
        for i in order:
            try: Q[i],M=cv2.findTransformECC(T,g[i],M.copy(),cv2.MOTION_EUCLIDEAN,(3,80,1e-5),None,3)
            except cv2.error: Q[i]=0
            A=np.vstack([M,[0,0,1]])@off; A[0,2]-=60; A[1,2]-=60; R[i]=A[:2].copy()
    S=smoothed(np.array(R),1.0); D=[]
    for i in range(n): u=pt(S[i],c); u,_=CT.snap(gw(O[i]),u,sg*ORI[v,'r'],reach=2.5,stiff=1.2,far=.05,clear=.15); D.append(CT.smooth(u,5))
    return D,1-Q
def rim(O):
    "the left edge of the glass half from the front: where the picture begins below the camera, and as round above it"
    L=[]
    for o in O:
        a=o[...,3]>128; x=np.array([np.argmax(a[y,160:330])+160 if a[y,170:330].any() else 999 for y in range(116,158)],float); y=np.arange(116,158,dtype=float); ok=(x>176)&(x<300); med=np.median(x[ok][:22]) if ok.any() else 0; ok&=np.abs(x-med)<9
        xm=np.percentile(x[ok],8) if ok.any() else L[-1][0]; low=ok&(x<xm+1.2); yc=np.clip(np.median(y[low]),122,142) if low.any() else L[-1][1]; L.append((xm,yc,.0092))
    L=np.array(L); L=np.stack([cv2.GaussianBlur(cv2.medianBlur(L[:,k:k+1].astype(np.float32),5),(1,9),0)[:,0] for k in range(3)],1); R=[]
    return L
def motions(O,p,v):
    if v>=2: return motion(p,v)
    m=np.zeros((H,W),np.float32)
    if v==0: m[122:172,203:226]=1; m[122:172,400:424]=1
    else: m[140:262,441:472]=1; m[66:98,404:434]=1
    M,cc=follow(O,m) if False else follow_parts(O,v); return smoothed(M,1.5)
def follow_parts(O,v):
    "the pack moves as a whole: shift of the near box and of the lamp of the old drawings, and the turn between them"
    B=((441,128,473,262),(400,64,438,100)) if v==1 else ((201,122,222,172),(402,118,424,172)); L=[]
    for x0,y0,x1,y1 in B:
        T=cv2.GaussianBlur(greyp(O[0]),(0,0),1)[y0:y1,x0:x1]; px=py=0.; P=[None]*len(O)
        for order,st in ((range(0,len(O)//2+1),0),(range(len(O)-1,len(O)//2,-1),0)):
            px=py=0.
            for i in order:
                g=cv2.GaussianBlur(greyp(O[i]),(0,0),1); a,b=int(round(x0+px))-9,int(round(y0+py))-9; r=cv2.matchTemplate(cv2.copyMakeBorder(g,40,40,40,40,cv2.BORDER_CONSTANT,value=110)[b+40:b+40+y1-y0+18,a+40:a+40+x1-x0+18],T,cv2.TM_CCOEFF_NORMED); _,m,_,l=cv2.minMaxLoc(r); sx=sy=0.
                if 0<l[0]<r.shape[1]-1: q=r[l[1],l[0]-1:l[0]+2]; d=q[0]-2*q[1]+q[2]; sx=.5*(q[0]-q[2])/d if d<0 else 0
                if 0<l[1]<r.shape[0]-1: q=r[l[1]-1:l[1]+2,l[0]]; d=q[0]-2*q[1]+q[2]; sy=.5*(q[0]-q[2])/d if d<0 else 0
                px,py=a+l[0]+sx-x0,b+l[1]+sy-y0; P[i]=(px,py,m)
        L.append(np.array(P))
    M=[]; c=[((a+c_)/2,(b+d)/2) for a,b,c_,d in B]
    for i in range(len(O)):
        d0=np.subtract(c[1],c[0]); d1=d0+L[1][i,:2]-L[0][i,:2]; a=np.arctan2(d1[1],d1[0])-np.arctan2(d0[1],d0[0]); a=np.clip(a,-.12,.12); R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]); m0=np.add(c[0],c[1])/2; m1=m0+(L[0][i,:2]+L[1][i,:2])/2; M.append(np.c_[R,m1-R@m0])
    return np.array(M),np.minimum(L[0][:,2],L[1][:,2])
def pieces(p,v):
    O,n=film(p,v); M=motions(O,p,v)
    if v<2: # what stood beside his helmet and is no more
        z=np.zeros((H,W),np.float32)
        if v==0: pass
        else: z[58:97,392:440]=1; z[90:97,378:440]=1
        O=[o*(1-warp(z,M[i]).clip(0,1))[...,None] for i,o in enumerate(O)]
    R=outlines(O,v) if v<4 else {}
    return O,n,M,R
def cut(P,soft=.6): return poly(P,soft)
def compose(p,v,O,n,M,R,pick=None):
    out=[]; idx=range(len(O)) if pick is None else pick
    if v<3: pl=plate(p,v,n)
    for i in idx:
        o=O[i]; Mi=M[i]
        if v==0:
            l=R['l'][i]-CT.normals(R['l'][i],1)*0; r=R['r'][i]; off=np.maximum(cut(np.vstack([grow(R['l'][i],ORI[0,'l']),[(l[-1,0]-20,l[-1,1]+24),(0,l[-1,1]+24),(0,l[0,1])]])),cut(np.vstack([grow(r,ORI[0,'r']),[(r[-1,0]+20,r[-1,1]+24),(W,r[-1,1]+24),(W,r[0,1])]])))
            gold=((o[...,0]-o[...,2]>60)&(o[...,0]>110)&(o[...,3]>200)&(Y_<125)&(X_>205)&(X_<420)&(o[...,1]>.55*o[...,0])).astype(np.uint8); gold=cv2.morphologyEx(gold,cv2.MORPH_OPEN,np.ones((5,5),np.uint8)); nb,lb,sb,_=cv2.connectedComponentsWithStats(gold,connectivity=8); gy,gx_=np.nonzero(np.isin(lb,[z_ for z_ in range(1,nb) if sb[z_,4]>120])); q_=[np.stack([gx_,gy],1).astype(np.float32)]+[R[z_][i][R[z_][i][:,1]<150].astype(np.float32) for z_ in 'lr']; hu=cv2.convexHull(np.vstack(q_))[:,0]; hm=np.zeros((H,W),np.uint8); cv2.fillConvexPoly(hm,np.round(hu).astype(np.int32),255); hm=cv2.dilate(hm,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))); hm=cv2.GaussianBlur(hm,(0,0),.7).astype(np.float32)/255; up=np.zeros((H,W),np.float32); yu=int(max(R['l'][i][0,1],R['r'][i][0,1]))+3; up[:yu]=1-hm[:yu]; off=np.maximum(off,up); out.append(behind(o,off,warp(pl,Mi)))
        elif v==1:
            c=grow(R['r'][i],ORI[1,'r']); low=pt(Mi,[(452,308.5),(455.8,314),(455.8,352)]); off=cut(np.vstack([c,low,[(W,low[-1,1]),(W,0),(c[0,0]+24,0),(c[0,0]+24,c[0,1]-3),(c[0,0]+1,c[0,1])]])); xm,yc,a_=R['rim'][i]; e_=xm-.8+a_*(Y_-yc)**2; cam=np.clip((e_-X_)/1.0+.5,0,1)*(Y_<yc)*(Y_>50); k3=o[...,3]; gold=((o[...,0]-o[...,2]>45)&(k3>200)&(Y_<125)).astype(np.uint8); gold=cv2.morphologyEx(gold,cv2.MORPH_OPEN,np.ones((5,5),np.uint8)); gold=cv2.GaussianBlur(cv2.dilate(gold,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))).astype(np.float32),(0,0),.6); cam=cam*(1-gold); q=o*(1-cam)[...,None]; out.append(behind(q,trim(off,90,170),warp(pl,Mi)))
        elif v==2:
            c=grow(R['r'][i],ORI[2,'r']); s1=pt(Mi,[(353,153),(356.3,156),(356.3,400)]); off=cut(np.vstack([c,s1,[(W,s1[-1,1]),(W,0),(c[0,0],0)]])); k=warp(pl,Mi); out.append(behind(o,off,k))
        elif v==3:
            Mi_=np.array(Mi,np.float64); N=Mi_; h=cv2.warpAffine(o,N.astype(np.float32),(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP).clip(0,255) # where the old box stood before the helmet its white goes on
            f=h.copy(); col=h[96:143,304:309].mean(1); col[:,3]=255; f[96:143,309:]=col[:,None]; zone=np.clip((X_-309)/3,0,1)*np.clip((Y_-95.5)/2,0,1)*np.clip((143-Y_)/2,0,1)*(X_<349); back=cv2.warpAffine(f*zone[...,None],N.astype(np.float32),(W,H),flags=cv2.INTER_LINEAR).clip(0,255); mm=cv2.warpAffine(zone.astype(np.float32),N.astype(np.float32),(W,H),flags=cv2.INTER_LINEAR).clip(0,1)[...,None]
            ce,th,r_=edge3(o,rigid(R['r'][0],R['r'][i]),Mi_,R['r'][0]); o=o*(1-mm)+back; o,cp=round_(o,ce,th,r_); 
            if p==3 and 62<=i<=140: # a light knob in the shade, of this film only
                ys_=np.arange(122,144); cc=o[ys_,296:301].mean(1); w_=(np.clip((X_[122:144,302:336]-302)/3,0,1)*(np.hypot(X_-ce[0],Y_-ce[1])<np.interp(np.arctan2(Y_-ce[1],X_-ce[0]),th,r_)-1)[122:144,302:336]*(o[122:144,302:336,3]>200)*(o[122:144,302:336,:3].mean(2)>140))[...,None]; o[122:144,302:336]=o[122:144,302:336]*(1-w_)+cc[:,None]*w_
            cp=pt(cv2.invertAffineTransform(Mi_),cp)
            c=pt(Mi_,cp); gone=cut(np.vstack([c,pt(Mi,[(352,152)]),[(W,c[-1,1]+40),(W,0),(c[0,0]+14,0),(c[0,0]+14,c[0,1]-3)]])); off0=warp(((X_>413)&(Y_<396)|(X_>347)&(Y_<146)).astype(np.float32),Mi); q=o*(1-np.maximum(gone,off0))[...,None]; out.append(over(q,warp(n*poly(P3,.5)[...,None],Mi).clip(0,255)))
        else: raise SystemExit
    return out
X_,Y_=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32))
TH=np.radians(np.arange(-78,31,1.5))
def edge3(o,K,M,c0):
    "how far from its middle the white of the helmet reaches, in every direction to the right; where the old box hid it, as round as it is beside it"
    ce=pt(K,[(288,120)])[0]; cd=CT.dense(CT.smooth(CT.dense(np.array([tuple(q) for q in c0 if q[1]<100]+[(345.5,105.5),(350,116),(352,128),(351,140),(347,154)],float)),3)); rot=np.arctan2(K[1,0],K[0,0]); v=cd-np.array([288,120.]); a=np.arctan2(v[:,1],v[:,0]); re=np.interp(TH-rot,a,np.hypot(v[:,0],v[:,1]))-1.0
    al=o[...,3]; c=o[...,:3]*255/np.maximum(al,1)[...,None]; lu=c.mean(2); white=((al>190)&(lu>158)&(np.ptp(c,2)<44)).astype(np.float32); I=cv2.invertAffineTransform(np.array(M,np.float64)); rr=np.arange(40,112,.5); PX=ce[0]+np.cos(TH)[:,None]*rr; PY=ce[1]+np.sin(TH)[:,None]*rr; w=cv2.remap(white,PX.astype(np.float32),PY.astype(np.float32),cv2.INTER_LINEAR); qx=I[0,0]*PX+I[0,1]*PY+I[0,2]; qy=I[1,0]*PX+I[1,1]*PY+I[1,2]; hid=((qx>313)&(qy>97)|(qy>134)&(qx>281)); d=np.full(len(TH),np.nan)
    for k in range(len(TH)):
        ok=(rr>re[k]-9)&(rr<re[k]+9); z=np.nonzero(ok&(w[k]<.5))[0]
        if not len(z): continue
        z=z[0]
        if hid[k,:z+4].any() or rr[z]<=re[k]-8.6: continue
        d[k]=rr[z]-.25-re[k]
    good=np.isfinite(d)
    if good.sum()<8: d=np.zeros(len(TH))
    else:
        x=np.arange(len(TH)); p=np.polyfit(x[good],d[good],2); g=good&(np.abs(np.polyval(p,x)-d)<2.2); g=g if g.sum()>7 else good; last=x[g].max(); d=np.interp(x,x[g],d[g]); d=np.where(x>last,d[last]*np.clip(1-(x-last)/22.,0,1),d); d=cv2.GaussianBlur(cv2.medianBlur(d.astype(np.float32)[:,None],5),(1,9),sigmaX=1,sigmaY=2)[:,0]
    return ce,TH,re+d
def round_(o,ce,th,r_):
    "nothing hangs on its edge, and nothing dark lies just inside"
    dx,dy=X_-ce[0],Y_-ce[1]; rad=np.hypot(dx,dy); ang=np.arctan2(dy,dx); lim=np.interp(ang,th,r_); use=np.clip((ang-np.radians(-66))/.12,0,1)*np.clip((np.radians(17)-ang)/.1,0,1)*(rad>30); out_=np.clip(rad-lim-1.3,0,1)*use*(rad<lim+30); q=o*(1-out_)[...,None]
    al=np.maximum(q[...,3:],1); lu=(q[...,:3]*255/al).mean(2); inner=np.stack([ce[0]+dx/np.maximum(rad,1)*(lim-30),ce[1]+dy/np.maximum(rad,1)*(lim-30)]).astype(np.float32); s_=cv2.remap(q,inner[0],inner[1],cv2.INTER_LINEAR); bad=((rad<lim+.3)&(rad>lim-27)&(use>.5)&((lu<136)|(q[...,3]<215))).astype(np.uint8); bad=cv2.GaussianBlur(cv2.dilate(bad,np.ones((5,5),np.uint8)).astype(np.float32),(0,0),.8)*(use>.3)*np.clip(lim+.6-rad,0,1); q=q*(1-bad[...,None])+s_*bad[...,None]
    k=np.radians(-64)<th; k&=th<np.radians(16); L=np.stack([ce[0]+np.cos(th[k])*(r_[k]+.7),ce[1]+np.sin(th[k])*(r_[k]+.7)],1); ln=np.zeros((H*4,W*4),np.uint8); cv2.polylines(ln,[np.round((L+.5)*4*16).astype(np.int32)],False,255,7,cv2.LINE_AA,4); ln=cv2.resize(ln,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)/255; ln=ln*np.clip(use*1.5,0,1); q=q*(1-ln[...,None])+np.float32((27,27,31,255))*ln[...,None]; return q.clip(0,255),L
HELM={}
def helm(p,O,c0):
    "the back of his helmet half from behind, whole: as in the first drawing, and behind the box as round as it is beside it. And where it is used"
    if p in HELM: return HELM[p]
    o=O[0]; cd=CT.dense(np.array([tuple(q) for q in c0 if q[1]<100]+[(345.5,105.5),(350,116),(352,128),(351,140),(348,152)],float)); cd=CT.dense(CT.smooth(cd,3)); f=o.copy(); col=o[96:153,306:310].mean(1); col=cv2.GaussianBlur(col[:,None].astype(np.float32),(1,3),sigmaX=1,sigmaY=1)[:,0]; col[:,3]=255
    for y,c_ in zip(range(96,153),col): f[y,311:]=c_ if y<141 else col[44]
    inside=cut(np.vstack([cd,[(200,cd[-1,1]),(200,cd[0,1])]]),.5); ln=np.zeros((H*4,W*4),np.uint8); cv2.polylines(ln,[np.round((cd[cd[:,1]>90]+.5)*4*16).astype(np.int32)],False,255,7,cv2.LINE_AA,4); ln=cv2.resize(ln,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)/255; inside=np.where(Y_<cd[0,1]+1,(o[...,3]/255),inside); f=f*(1-ln[...,None])+np.float32((27,27,31,255))*ln[...,None]; f=f*np.maximum(inside,ln)[...,None]
    m=np.where(Y_<98,np.clip((X_-312)/8,0,1),np.clip((X_-308.5)/3,0,1))*np.clip((139-Y_)/3,0,1)*(X_<392)*(Y_>58); HELM[p]=(f.clip(0,255),m.astype(np.float32),np.maximum(inside,ln).astype(np.float32),cd); return HELM[p]
def rigid(a,b):
    "how the outline a lies in b: turned and moved, nothing else"
    a,b=np.array(a,float),np.array(b,float); ma,mb=a.mean(0),b.mean(0); u,_,vt=np.linalg.svd((a-ma).T@(b-mb)); r=(u@np.diag([1,np.sign(np.linalg.det(u@vt))])@vt).T; return np.c_[r,mb-r@ma]
def grow(P,sg,by=1.3): return P+CT.normals(P,sg)*by
def behind(o,off,k): k=k.clip(0,255); q=o*(1-off)[...,None]; return q+k*(1-q[...,3:]/255)
def trim(off,y0,y1,k=9):
    "thin spikes are none of his"
    a,b=max(0,y0-20),y1+20; keep=cv2.morphologyEx(1-off[a:b],cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))); r=off.copy(); r[y0:y1]=np.maximum(off[y0:y1],1-keep[y0-a:y1-a]); return r
if __name__=='__main__':
    for p in map(int,sys.argv[1].split(',')):
        for v in map(int,sys.argv[2].split(',')):
            O,n,M,R=pieces(p,v); pick=[int(x) for x in np.linspace(0,184,12)]; q=compose(p,v,O,n,M,R,pick); im=[]
            for i,o in zip(pick,q):
                z=(o[...,:3]+BG*(1-o[...,3:]/255)).clip(0,255).astype(np.uint8)[...,::-1].copy(); cv2.putText(z,str(i),(200,50),0,.6,(0,255,255),1); im.append(z[36:330,170:490])
            cv2.imwrite('/dev/shm/t/fr_%d_%d.jpg'%(p,v),cv2.resize(np.vstack([np.hstack(im[:6]),np.hstack(im[6:])]),None,fx=.97,fy=.97,interpolation=cv2.INTER_AREA),[1,92]); print(p,v,{k:round(float(np.max(R[k])),2) for k in R if k.endswith('q')},flush=True)
