"the way down through the sky: one flat thing, and what stands before it only near the end"
from calm import *
MV=movie('sq1'); a0,b0=98,164; st=lambda x,a,b:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1)); SC=np.diag([W/w,H/h,1.]); H3=lambda M_:np.vstack([M_,[0,0,1]]).astype(np.float64)
S={i:smooth(pic(MV,i)).astype(np.float32) for i in range(a0,b0)}; g={i:bl(gray(S[i].astype(np.uint8)).astype(np.float32),1.5) for i in S}
X={a0:np.float32([[1,0,0],[0,1,0]])}; V=X[a0].copy(); Q=[]
for i in range(a0+1,b0): # only up and down
    best=(0,V)
    for s in (V,V+np.float32([[0,0,0],[0,0,3]]),V-np.float32([[0,0,0],[0,0,3]]),X[a0]*1.):
        try: e,B=cv2.findTransformECC(g[i-1],g[i],s.astype(np.float32).copy(),cv2.MOTION_TRANSLATION,(3,100,1e-7),None,5)
        except cv2.error: continue
        if e>best[0]: best=(e,B)
    V=best[1]; Q.append(best[0]); X[i]=(H3(V)@H3(X[i-1]))[:2]
Y=np.stack([X[i][:,2] for i in range(a0,b0)]).astype(np.float64); n=len(Y); D3=np.diff(np.eye(n),3,axis=0); Z=np.linalg.solve(np.eye(n)+6*D3.T@D3,Y); Z[:4]=Y[:4]*0+Z[:4]; print('worst',min(Q).__round__(3),'moved',np.abs(Z-Y).max(0).round(2)); print(np.diff(Y[:,1]).round(1).tolist()); print((Y[:,0]).round(1).tolist()[::6])
def at_(t): t=np.clip(t-a0,0,n-1); j=int(np.clip(np.floor(t)-1,0,n-4)); u=t-j; return sum(np.prod([(u-m)/(l-m) for m in range(4) if m!=l])*Z[j+l] for l in range(4))
KS=[0,121,133,157]; pos=lambda k:at_(max(k,a0)); P={}
for k in KS:
    q=painted(k).astype(np.float32); o=smooth(lowpic('sq1',k)).astype(np.float32); P[k]=q+cv2.resize(bl(o-cv2.resize(q,(w,h),interpolation=cv2.INTER_AREA),9),(W,H),interpolation=cv2.INTER_CUBIC)
def look(t):
    lo=[k for k in KS if k<=t][-1]; hi=[k for k in KS if k>t][:1]; C=np.zeros((H,W,3),np.float32); T_=np.zeros((H,W),np.float32)+1e-6; x0=100 if lo==0 else lo
    s=st((t-x0)/(hi[0]-x0),.15,.85) if hi else 0.
    for k,r in [(lo,1-s)]+[(k,s) for k in hi]+[(k,1e-3) for k in KS if k!=lo and k not in hi]:
        d=(at_(t)-pos(k))*[W/w,H/h]; A=np.float32([[1,0,d[0]],[0,1,d[1]]])
        if abs(d[1])>H: continue
        f=lambda a,m=cv2.INTER_LINEAR,**z:cv2.warpAffine(a,A,(W,H),flags=m,**z); inn=f(np.clip(np.minimum(Yb,H-1-Yb)/60.,0,1),borderValue=0); inn=np.maximum(inn,f(np.ones((H,W),np.float32))*1e-3); C+=((max(r,2e-3))*inn)[...,None]*f(P[k],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); T_+=max(r,2e-3)*inn
    return C/T_[...,None]
if __name__=='__main__':
    if len(sys.argv)>1:
        f='part2/00b_0100'; p=writer(f)
        for m in range(2*57): p.stdin.write(look(100+m/2).clip(0,255).astype(np.uint8).tobytes())
        done(p,f)
    else:
        R=[]
        for t in (100,106,112,118,124,130,138,144,148,152,155,156.5): q=np.vstack([cv2.resize(pic(MV,int(t)),(800,600),interpolation=0),cv2.resize(look(t).clip(0,255).astype(np.uint8),(800,600),interpolation=3)]); cv2.putText(q,str(t),(5,30),0,1,(0,255,255),2); R.append(q)
        cv2.imwrite('/tmp/a.jpg',np.vstack([np.hstack(R[k:k+4]) for k in (0,4,8)]),[1,90])
