"the sun that comes up beside the asteroid: its first pictures were stored in squares, here it is drawn from its own round light"
from render import *
from shots import movie,pic
M_=movie('sq1'); a0,n0=3347,54; v=cv2.VideoCapture('part2/11_3347.mp4'); F=[v.read()[1] for _ in range(n0)]; v=cv2.VideoCapture('part2/11_3374.mp4'); L=v.read()[1]
v=cv2.VideoCapture('part2/11_3374.mp4'); v.set(1,8); L=v.read()[1].astype(np.float32); tL=3378.
Y,X=np.mgrid[0:H,0:W].astype(np.float32)
def cen(p,thr=205): g=cv2.GaussianBlur(p,(0,0),3)[:400].min(2)*0+cv2.GaussianBlur(p,(0,0),3)[:400].max(2); m=g>g.max()-22; y,x=np.nonzero(m); return x.mean(),y.mean()
T=[];C=[]
for t in (3360,3364,3368,3373): T.append(t); C.append(cen(F[(t-a0)*2]))
T.append(tL); C.append(cen(L)); C=np.array(C); fx=np.polyfit(T,C[:,0],1); fy=np.polyfit(T,C[:,1],1); print(C.round(1),fx,fy)
low=lambda t:(np.interp(t,[3352,3355,3360,3368,3378],[887,857,809,741,645]),944.)
def prof(p,c,half):
    r=np.hypot(X-c[0],Y-c[1]); m=(X>c[0]+np.abs(Y-c[1])*.3) if half else np.ones_like(r,bool); P=np.array([np.median(p[(r>=k)&(r<k+1)&m],0) for k in range(330)]); s=np.median(P[290:],0); P=np.clip(P-s,0,None); e=np.clip((285-np.arange(330))/40.,0,1); return P*e[:,None]
PS,PL_=prof(L,cen(L),True),prof(L,low(tL),False); print(PS[::30].round(0).tolist())
def put(P,c,g): r=np.hypot(X-c[0],Y-c[1]); return np.stack([np.interp(r,np.arange(330)+.5,P[:,k]) for k in range(3)],-1).astype(np.float32)*g
sun=lambda t:(np.polyval(fx,t),np.polyval(fy,t))
def gain(i,c,r0,r1):
    q=cv2.resize(pic(M_,i),(W,H),interpolation=1).astype(np.float32).sum(2); r=np.hypot(X-c[0],Y-c[1]); m=(r>r0)&(r<r1)&(X>c[0]); return q[m].mean()
gs={i:gain(i,sun(i),55,170) for i in range(3347,3375)}; gl={i:gain(i,low(i),0,90) for i in range(3347,3375)}; z=lambda g:{i:np.clip((g[i]-g[3349])/(np.mean([g[k] for k in range(3366,3374)])-g[3349]),0,1.1) for i in g}; gs,gl=z(gs),z(gl); print([round(float(gs[i]),2) for i in range(3349,3370)],[round(float(gl[i]),2) for i in range(3349,3370)])
G=lambda g,t:(g[int(t)]+g[min(int(t)+1,3374)])/2 if t%1 else g[int(t)]
b0=F[(3350-a0)*2].astype(np.float32); far=F[(3364-a0)*2].astype(np.float32)
s_,_=cv2.phaseCorrelate(cv2.GaussianBlur(b0[380:820,:430],(0,0),2).max(2),cv2.GaussianBlur(far[380:820,:430],(0,0),2).max(2)); print('moves',s_)
p=writer('part2/11b_3347'); R=[]
for n in range(n0):
    t=a0+n/2; q=F[n].astype(np.float32)
    if t>3350:
        u=(t-3350)/14; b=cv2.warpAffine(b0,np.float32([[1,0,s_[0]*u],[0,1,s_[1]*u]]),(W,H),borderMode=cv2.BORDER_REPLICATE); o=np.maximum(b,0)*(1-.0*u); S1,S2=put(PS,sun(t),G(gs,t)),put(PL_,low(t),G(gl,t)); o=255-(255-o)*(1-S1/255)*(1-S2/255)
        k=np.clip((t-3360)/6,0,1); k=k*k*(3-2*k); q=o*(1-k)+q*k
    q=q.clip(0,255).astype(np.uint8); p.stdin.write(q.tobytes())
    if t in (3350.5,3351,3352,3353,3354.5,3356,3359,3362,3364.5,3368): R.append(cv2.resize(q,(720,540),interpolation=3))
done(p,'part2/11b_3347'); cv2.imwrite('/tmp/a.jpg',np.vstack([np.hstack(R[:5]),np.hstack(R[5:])]))
