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
    if v==1:
        E=np.array([(343,73),(351,76.7),(362,85),(373.3,97),(382.6,111.9),(388,126.7),(388.5,141.5),(385,154.4),(379.5,164.5),(375.5,170),(388,176.5),(399.3,182.2),(414,191.5),(423.3,204.4),(429,219.3),(435.6,236),(439.3,249),(440,258),(441.9,269.3),(440,284),(432.6,299),(428.9,306.3),(428,311)],float); b=lambda y:float(np.interp(y,E[:,1],E[:,0]))
        o=extend(n,b,330,74,311,away=2.6); q=extend(n,lambda y:b(y)+3.2,330,74,311,away=2.6); o[74:160]=q[74:160]; side=np.median(q[116:156,370:380].reshape(-1,4),0); z=np.arange(W)[None,:,None]; mid_=np.stack([np.full(W,b(y)+6.0) for y in range(112,160)])[...,None]; o[112:160]=np.where(z<mid_,side,o[112:160])
        ink=np.float32((26,27,32,255)); back=np.float32((60,65,75,255))
        o[74:,:337]=0
        for y in range(60,102): o[y,:int(b(y)+6) if y>74 else 360]=0
        for y in range(160,311): # between the two upright boxes, behind his back
            o[y,337:395]=back
            o[y,337:345]=(46,49,58,255); o[y,336:339]=ink; o[y,386:394]=(74,80,91,255)
            if y>182: o[y,394:397]=ink
        o[137:183,393:396]=ink; o[441:]=0; o[311:441,:362]=0
        o[60:102]=0; l2=toned(key(p,2),tone_of[p,2]); lm=poly([(355,121),(355,112),(357.5,109),(359,97),(362,90),(368,86),(381,86),(387,90),(390,97),(391.5,109),(394,112),(394,121)],.4); o=over(o,cv2.warpAffine(l2*lm[...,None],np.float32([[1,0,16.5],[0,1,-17.6]]),(W,H)).clip(0,255)); o[104:160,336:339]=ink; o[159:162,337:390]=ink
        for y in range(100,112): # the bevel of its far corner
            z=339+max(0,(111-y)); o[y,330:z]=0; o[y,z:z+2]=ink if o[y,z+4,3]>200 else o[y,z:z+2]
        return o
    if v==2:
        b=lambda y:float(np.interp(y,*EDGE_)); o=extend(n,b,330,109,153,away=2.5); 
        for y in range(60,109): o[y,:int(b(y)+2.5)]=0
        o[152:346,356:358]=(26,27,32,255); o[:117,:354]=0; side=np.median(o[124:150,338:350].reshape(-1,4),0); z=np.arange(W)[None,:,None]; mm=np.stack([np.full(W,b(y)+3.5) for y in range(119,152)])[...,None]; o[119:152]=np.where(z<mm,side,o[119:152]); o[117:119,330:358]=(26,27,32,255); o[151:153,330:358]=(26,27,32,255); o[153:322,330:356]=(56,61,71,255); o[153:322,338:346]=(70,76,87,255); o[153:322,330:333]=(26,27,32,255); o[320:323,330:356]=(26,27,32,255); o[117:153,330:332]=(26,27,32,255); o[:,:330]=0; return o
def side_step(p,v): return int(round(float(F[3,v][0,2]-F[p,v][0,2]))) if v<4 else 0
tone_of={}
def film(p,v):
    t=s.find(p,0,v)[0]; C,A=s.draw(t); d=side_step(p,v); O=[prem(q[...,:3],q[...,3]) for q in (place(C[i],A[i],t,ox=300+d) for i in range(len(C)))]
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
            c=grow(R['r'][i],ORI[3,'r']); gone=cut(np.vstack([c,pt(Mi,[(343,137),(352,150)]),[(W,c[-1,1]+40),(W,0),(c[0,0]+14,0),(c[0,0]+14,c[0,1]-3)]])); gone=trim(gone,62,140); off0=warp(((X_>413)&(Y_<396)|(X_>347)&(Y_<146)).astype(np.float32),Mi); q=o*(1-np.maximum(gone,off0))[...,None]; out.append(over(q,warp(n*poly(P3,.5)[...,None],Mi).clip(0,255)))
        else: raise SystemExit
    return out
X_,Y_=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32))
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
