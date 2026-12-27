"place 50: the staff in the five colours of the game: joined/50_<n>.png (green, purple, orange: the states 1, 2, 3 of the thing 884) and hd/2050.png (silver)"
import sys,os,pickle,numpy as np,cv2
D=os.getcwd(); sys.path.insert(0,'/home/claude/work/py'); os.chdir('/home/claude/work/py'); from shown import R; os.chdir(D)
r=R[50]; o=[o for o in r.obs if o['nr']==884][0]; rod,hand=pickle.load(open('/tmp/rod50.pkl','rb')); F=6; OX=62
im=cv2.imread('hd/50.png').astype(np.float32); H,W=im.shape[:2]; print(im.shape); A=cv2.imread('/tmp/a50.png',0).astype(np.float32)/255
# where the staff lies: the band between its two long edges, from the pixels of the game
y,x=np.nonzero(rod); p=np.stack([x,y],1).astype(np.float64); far=(x<70)|(x>100); c=p.mean(0)
best=None
for a in np.arange(-60,-10,.25):
    t=np.radians(a); n=np.array([-np.sin(t),np.cos(t)]); v=p@n; w=np.percentile(v,99)-np.percentile(v,1)
    if best is None or w<best[0]: best=(w,a,np.percentile(v,.5),np.percentile(v,99.5))
w,a,v0,v1=best; t=np.radians(a); n=np.array([-np.sin(t),np.cos(t)]); print('staff at',a,'deg, width',w)
yy,xx=np.mgrid[0:H,0:W].astype(np.float32); V=((xx+.5)/F-OX-.5)*n[0]+((yy+.5)/F-.5)*n[1]
# its picture: painted pixels that are not skin and not sky
low=cv2.resize(np.pad(rod.astype(np.float32),((0,0),(OX,444-OX-rod.shape[1]))),(W,H),interpolation=cv2.INTER_CUBIC)
b,g,rr=[cv2.GaussianBlur(im[...,i],(0,0),2) for i in range(3)]; skin=((g>62)&(g>.42*rr)&(cv2.resize(np.pad(hand.astype(np.uint8),((0,0),(OX,444-OX-hand.shape[1]))),(W,H),interpolation=0)>0)).astype(np.uint8)
hi=cv2.resize(np.pad(hand.astype(np.float32),((0,0),(OX,444-OX-hand.shape[1]))),(W,H),interpolation=cv2.INTER_CUBIC)
band=(V>v0-1.2)&(V<v1+1.2); body=cv2.GaussianBlur(np.pad(A,((92*F,0),(OX*F,W-OX*F-A.shape[1]))),(0,0),.8)
gc=np.full((H,W),cv2.GC_BGD,np.uint8); z=(slice(80*F,200*F),slice(60*F,215*F)); near=cv2.dilate((low>.3).astype(np.uint8),np.ones((21,21)))>0
gc[near&(body>.5)]=np.where(low>hi,cv2.GC_PR_FGD,cv2.GC_PR_BGD)[near&(body>.5)]; gc[(cv2.erode((low>.5).astype(np.uint8),np.ones((25,25)))>0)&(body>.5)]=cv2.GC_FGD; gc[cv2.erode((hi>.5).astype(np.uint8),np.ones((19,19)))>0]=cv2.GC_BGD
q=gc[z].copy(); cv2.grabCut(im[z].clip(0,255).astype(np.uint8),q,None,np.zeros((1,65)),np.zeros((1,65)),4,cv2.GC_INIT_WITH_MASK); m=np.zeros((H,W),np.float32); m[z]=((q==1)|(q==3)); m*=band
k,l,s,_=cv2.connectedComponentsWithStats(m.astype(np.uint8)); m=np.isin(l,[i for i in range(1,k) if s[i,4]>1500]).astype(np.float32); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((9,9))); soft=cv2.GaussianBlur(m,(0,0),1.1)[...,None]
Vb=((V-v0)*8).round().astype(int).clip(0,int((v1-v0)*8)+8); N=Vb.max()+1
prof=lambda I,M:np.stack([np.array([np.median(I[...,i][M&(Vb==j)]) if (M&(Vb==j)).sum()>20 else np.nan for j in range(N)]) for i in range(3)],1)
def fill(P):
    for i in range(3): v=P[:,i]; ok=~np.isnan(v); P[:,i]=np.interp(np.arange(N),np.nonzero(ok)[0],v[ok])
    return cv2.GaussianBlur(P.astype(np.float32),(1,9),1e-3,None,1.6)
lum=im@np.float32([.114,.587,.299]); own=fill(prof(np.dstack([lum]*3),m>.5))[:,0]; detail=((lum+22)/(own[Vb]+22)).clip(.72,1.3); detail=1+(detail-1)*.7
def painted(st,pal):
    s_=r.pic.copy(); 
    if st: r.obj(o,st,s_)
    lo=np.asarray(r.pals[pal])[s_][...,::-1].astype(np.float32); lo=np.pad(lo[:200,:rod.shape[1]],((0,0),(OX,444-OX-rod.shape[1]),(0,0))); big=cv2.resize(lo,(W,H),interpolation=cv2.INTER_NEAREST); M=cv2.resize(np.pad(rod.astype(np.uint8),((0,0),(OX,444-OX-rod.shape[1]))),(W,H),interpolation=0)>0
    P=fill(prof(big,M)); new=P[Vb]*detail[...,None]; return (im*(1-soft)+new*soft).clip(0,255)
if __name__=='__main__':
    B=[im]+[painted(s,s) for s in (1,2,3)]+[painted(0,4)]; cv2.imwrite('hd/2050.png',B[4].round().astype(np.uint8))
    T=pickle.load(open('things2.pkl','rb')); T['things']=[q for q in T['things'] if q['room']!=50]; I=pickle.load(open('info.pkl','rb'))
    for s in (1,2,3):
        q=r.pic.copy(); r.obj(o,s,q); d=q!=r.pic; y,x=np.nonzero(d); core=(x.min()//8*8,y.min()//8*8,x.max()//8*8+8,y.max()//8*8+8); X0,Y0,X1,Y1=[int(v) for v in (max(0,core[0]-8),max(0,core[1]-8),core[2]+8,min(200,core[3]+8))]
        i=len(T['things']); T['things'].append(dict(room=50,nr=884,st=s,core=core,box=(X0,Y0,X1,Y1),num=q)); f=cv2.resize(B[s],(444*5,1000),interpolation=cv2.INTER_AREA); cv2.imwrite(f'joined/50_{i}.png',f[Y0*5:Y1*5,(OX+X0)*5:(OX+X1)*5].round().astype(np.uint8)); print('thing',i,s,(X0,Y0,X1,Y1))
    pickle.dump(T,open('things2.pkl','wb')); I[87]=I[50]; I[2050]=I[50]; pickle.dump(I,open('info.pkl','wb'))
    cv2.imwrite('/tmp/c.jpg',np.hstack([cv2.resize(b[78*F:200*F,60*F:222*F],None,fx=.4,fy=.48,interpolation=3) for b in B]))
