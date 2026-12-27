"""the movie with the arm, in layers: the bay that never moves, the container at rest, and what moves (the arm, then arm and container) cut out of
its paintings and led along calm ways"""
from calm import *
import calm as CM
M=movie('pigout'); raw=lambda i:pic(M,i).astype(np.float32); st=lambda x,a,b:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1)); U=lambda a,i=cv2.INTER_CUBIC:cv2.resize(a.astype(np.float32),(W,H),interpolation=i)
S={i:smooth(pic(M,i)).astype(np.float32) for i in range(76)}
P={k:painted('p%d'%k).astype(np.float32) for k in PLAN[14][3]}
def big(m,n): # only the large pieces, without holes
    m=m.astype(np.uint8); k,l,s,_=cv2.connectedComponentsWithStats(m); o=np.zeros_like(m)
    for j in range(1,k):
        if s[j,4]>=n: o[l==j]=1
    k,l,s,_=cv2.connectedComponentsWithStats(1-o)
    for j in range(1,k):
        if s[j,4]<n: o[l==j]=1
    return o
# the old empty bay: before (without the container's place) and after
rest0=np.median([S[i] for i in (0,1)],0); after=np.median([S[i] for i in range(72,76)],0)
d=np.abs(bl(rest0,1.5)-bl(after,1.5)).max(2); lower=(YY/h>.33+.0*XX)&((YY/h)>(1.05-.72*XX/w)); atrest=big((d>14)&lower,3000); atrest=cv2.morphologyEx(atrest,cv2.MORPH_CLOSE,np.ones((15,15))); atrest=big(atrest,3000)
q=atrest.astype(np.float32)[...,None]; EMPTY=rest0*(1-q)+after*q
def old_moving(i,base): 
    d=np.abs(bl(S[i],1.0)-bl(base,1.0)).max(2); m=(d>15).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13))); return big(cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5))),900)
def edge(m,s=2.2): return np.clip((bl(U(m,cv2.INTER_LINEAR),4.)-.5)*s*2.2+.5,0,1)
def cutout(k,base,first): # the matte of a painting: where it differs from the painted place, led by the old one
    m=cv2.dilate(first,np.ones((9,9))); lo=np.abs(bl(P[k],2.)-bl(base,2.)).max(2); a=(lo>20).astype(np.uint8)*(U(m,0)>.5); a=cv2.morphologyEx(a.astype(np.uint8),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(25,25))); inn=cv2.erode(first,np.ones((9,9))); a=np.maximum(a,(U(inn,0)>.5).astype(np.uint8)); a=big(cv2.morphologyEx(a,cv2.MORPH_OPEN,np.ones((7,7))),6000); return np.clip((bl(a.astype(np.float32),2.6)-.5)*2.4+.5,0,1)
def tone(p,ref,mask=None,s=9.):
    lo=cv2.resize(p,(w,h),interpolation=cv2.INTER_AREA); r=ref-lo; m=np.ones((h,w),np.float32) if mask is None else mask.astype(np.float32); r=bl(r*m[...,None],s)/(bl(m,s)+1e-2)[...,None]; return p+U(r)
# the painted empty bay: the first painting, and under the container the last one
qa=edge(cv2.dilate(atrest,np.ones((7,7))))[...,None]; BAY=tone(P[0],rest0,1-atrest)*(1-qa)+tone(P[68],after,cv2.erode(1-old_moving(68,EMPTY),np.ones((5,5))))*qa; BAY=BAY.clip(0,255)
C0=tone(P[34],np.median([S[i] for i in range(0,34)],0),None); CM0=cutout(34,BAY,atrest)*edge(cv2.dilate(atrest,np.ones((3,3)))) 
class L_: pass
def layer(keys,a,b,base,behind=None):
    T=L_(); T.name='pigout'; T.ks=keys; T.S={}; T.E={}; T.F={}; T.m={}; dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); dis.setUseSpatialPropagation(True); dis.setFinestScale(1)
    for i in range(a,b): m=old_moving(i,base); m=m if behind is None else m*(1-behind); T.m[i]=m; e=bl(m.astype(np.float32),1.2)[...,None]; T.S[i]=(S[i]*e+np.float32((40,150,40))*(1-e)).astype(np.uint8); T.E[i]=clahe.apply(gray(T.S[i]))
    sift=cv2.SIFT_create(4000,contrastThreshold=.01); ft={i:sift.detectAndCompute(T.E[i],cv2.erode(T.m[i],np.ones((3,3)))*255) for i in T.S}
    def step(x,y): # the place in y of what is seen in x
        (pa,da),(pb,db)=ft[x],ft[y]
        if da is None or db is None or len(pa)<8 or len(pb)<8: return None
        z=[(pa[u.queryIdx].pt,pb[u.trainIdx].pt) for u,v in [q for q in cv2.BFMatcher().knnMatch(da,db,k=2) if len(q)==2] if u.distance<.78*v.distance]
        if len(z)<8: return None
        z=np.float32(z); A,ok=cv2.estimateAffine2D(z[:,0].copy(),z[:,1].copy(),method=cv2.RANSAC,ransacReprojThreshold=3.5); return np.vstack([A,[0,0,1]]) if A is not None and ok.sum()>=8 else None
    for k in keys:
        T.F[k,k]=np.zeros((h,w,2),np.float32)
        for r in (range(k+1,b),range(k-1,a-1,-1)):
            g=T.F[k,k]; last=k
            for i in r:
                if abs(i-k)>9: break
                A=step(i,k) if abs(i-k)<7 else None; A=A if A is not None and abs(np.linalg.det(A[:2,:2])-1)<.6 else None; c=[]
                s=step(i,last); s=s if s is not None else np.eye(3); sf=np.dstack([s[0,0]*XX+s[0,1]*YY+s[0,2]-XX,s[1,0]*XX+s[1,1]*YY+s[1,2]-YY]).astype(np.float32)
                c.append(sf+cv2.remap(g,XX+sf[...,0],YY+sf[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE))
                if A is not None: c.append(np.dstack([A[0,0]*XX+A[0,1]*YY+A[0,2]-XX,A[1,0]*XX+A[1,1]*YY+A[1,2]-YY]).astype(np.float32))
                o=T.m[i]>0; c+= [dis.calc(T.E[i],T.E[k],f.copy()) for f in c]; e=[np.minimum(np.abs(warp(T.S[k],f).astype(np.float32)-T.S[i]).max(2)[o],60).mean() for f in c]; g=c[int(np.argmin(e))]; T.F[k,i]=g; last=i
    T.error=lambda k,i,f:bl(np.abs(bl(warp(T.S[k],f).astype(np.float32),1.5)-bl(T.S[i].astype(np.float32),1.5)).max(2),2)
    T.G={}; T.H={}; T.l={}
    for k in keys:
        fr=[i for i in range(a,b) if (k,i) in T.F]; X0,C=ways(T,k,fr); km=at(cv2.erode(T.m[k],np.ones((3,3))).astype(np.float32),GX,GY); C=C*(km[None]>.5)+1e-5
        # one firm movement for all where nothing else is known, then the calm net
        for n in range(len(fr)):
            v=C[n]>.02
            if v.sum()>12: A=np.linalg.lstsq(np.c_[G0[v],np.ones(v.sum())]*C[n][v][:,None],X0[n][v]*C[n][v][:,None],rcond=None)[0]; X0[n][~v]=(np.c_[G0[~v],np.ones((~v).sum())]@A)
            elif n: X0[n]=X0[n-1]
        C=np.maximum(C,.004); X=calm(X0,C,14.,10.,6,90); lo=cv2.resize(P[k],(w,h),interpolation=cv2.INTER_AREA); km_=T.m[k].astype(np.float32); base_=bl(lo*km_[...,None],4)/(bl(km_,4)+.02)[...,None]; LL=[]
        for n,i in enumerate(fr):
            T.G[k,i]=X[n]; mi=T.m[i].astype(np.float32); T.H[k,i]=back(X[n],T.F[k,i])[0]; s=bl(S[i]*mi[...,None],4)/(bl(mi,4)+.02)[...,None]; s=at(s,X[n][...,0],X[n][...,1])-at(base_,GX,GY); ok=(at(mi,X[n][...,0],X[n][...,1])>.8)&(at(km_,GX,GY)>.8); s=np.repeat(s.mean(2,keepdims=True),3,2)*.8+s*.2; ok=ok.astype(np.float32); LL.append(bl(s*ok[...,None],1.6)/(bl(ok,1.6)+.05)[...,None])
            if n+1<len(fr): Y=(9*(X[n]+X[n+1])-X[n-1]-X[n+2])/16 if 0<n and n+2<len(fr) else (X[n]+X[n+1])/2; T.H[k,i+.5]=back(Y,T.H[k,i])[0]
        LL=even(np.stack(LL),1.8,30.)
        for n,i in enumerate(fr): T.l[k,i]=LL[n]
    return T
def show(T,mat,t,soft_=1.2):
    "the moving layer at this moment: colours and how much of them"
    i=int(t); u=t-i; ks=sorted(T.ks); c=[]
    for k in ks:
        if (k,t) in T.H and ((k,i) in T.l) and (not u or (k,i+1) in T.l): c.append(k)
    lo=[k for k in c if k<=t][-1:]; hi=[k for k in c if k>t][:1]
    if lo and hi: s=st((t-lo[0])/(hi[0]-lo[0]),.5-soft_/(hi[0]-lo[0]),.5+soft_/(hi[0]-lo[0])); A=[(lo[0],1-s),(hi[0],s)]
    else: A=[(k,1.) for k in lo+hi]
    C=np.zeros((H,W,3),np.float32); a=np.zeros((H,W,1),np.float32)
    for k,s in A:
        if s<.003: continue
        f=T.H[k,t]; x,y=Xb+cv2.resize(f[...,0],(W,H))*(W/w),Yb+cv2.resize(f[...,1],(W,H))*(H/h); m=cv2.remap(mat[k],x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[...,None]*s; l=T.l[k,i] if not u else T.l[k,i]*(1-u)+T.l[k,i+1]*u; C+=m*(cv2.remap(P[k],x,y,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)+cv2.resize(netat(l,f),(W,H))); a+=m
    return C,a
def all_(stills=None):
    r=CM0[...,None]; low_rest=S[1]*atrest[...,None]+rest0*(1-atrest[...,None]) # bay with the container at rest
    A=layer([7,14,20,34],1,37,rest0,cv2.erode(atrest,np.ones((3,3)))); full=BAY*(1-r)+C0*r
    matA={k:cutout(k,full,A.m[k]) for k in A.ks}
    B=layer([34,41,48,55,61],33,70,EMPTY); matB={k:cutout(k,BAY,B.m[k]) for k in B.ks}
    def one(t):
        if t<1: return full
        if t<36: C,a=show(A,matA,t); o=BAY*(1-a)+C; return o*(1-r)+C0*r
        if t>69: return BAY
        C,a=show(B,matB,t); o=BAY*(1-a)+C
        return o
    def out(t):
        o=one(t)
        if 34<=t<36: # the hand-over between the two ways of putting it together
            pass
        return o.clip(0,255).astype(np.uint8)
    if stills: return [out(t) for t in stills],matA,matB,A,B
    p=writer('part2/14_0000')
    for n in range(152): p.stdin.write(out(n/2).tobytes())
    done(p,'part2/14_0000')
if __name__=='__main__' and 1:
    if len(sys.argv)>1: all_()
    else:
        I=[3,5,9,12,17,24,30,33,35.5,36,38,40,43,45,47,50,52,54,56,57,58,60,62,64,66]; V,ma,mb,A,B=all_(I); R=[]
        for t,v in zip(I,V): q=np.vstack([cv2.resize(pic(M,int(t)),(640,480),interpolation=0),cv2.resize(v,(640,480),interpolation=3)]); cv2.putText(q,str(t),(5,30),0,1,(0,255,255),2); R.append(q)
        cv2.imwrite('/tmp/a.jpg',np.vstack([np.hstack(R[k:k+5]) for k in range(0,25,5)]),[1,90])
        cv2.imwrite('/tmp/b.jpg',np.vstack([np.hstack([cv2.resize(BAY,(480,360)),cv2.resize(C0*CM0[...,None],(480,360))]+[cv2.resize(ma[k],(480,360))[...,None].repeat(3,2)*255 for k in ma][:3]),np.hstack([cv2.resize(mb[k],(480,360))[...,None].repeat(3,2)*255 for k in mb])]))
