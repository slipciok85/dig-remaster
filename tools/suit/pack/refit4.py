from fitsheet import *
F=pickle.load(open(W_+'fit.pkl','rb'))
for p in (3,4,5):
    t=s.find(p,0,4)[0]; c,a=s.draw(t,0,1); T=place(c[0],a[0],t); N=np.load(W_+'new_4.npy'); M0=F[p,4].copy(); M0[0,2]+=8; m=np.zeros(T.shape[:2],np.uint8); m[200:396,240:362]=255
    f=cv2.warpAffine(N,M0,(560,680),flags=cv2.INTER_AREA); Q=np.eye(2,3,dtype=np.float32); b=lambda q,s_:cv2.GaussianBlur(q,(0,0),s_)
    for s_ in (5,1.5): cc,Q=cv2.findTransformECC(b(grey(T),s_),b(greyp(f),s_),Q,cv2.MOTION_AFFINE,(3,400,1e-7),m,3)
    I=cv2.invertAffineTransform(Q); I[0,1]=I[1,0]=0; M=(np.vstack([I,[0,0,1]])@np.vstack([M0,[0,0,1]]))[:2].astype(np.float32); F[p,4]=M; print(p,'%.3f'%cc,np.round(M,3).tolist())
pickle.dump(F,open(W_+'fit.pkl','wb'))
def grid(q,x0,y0,x1,y1,sc):
    q=q[y0:y1,x0:x1]; q=cv2.resize(q,None,fx=sc,fy=sc,interpolation=cv2.INTER_CUBIC)
    for x in range((x0+19)//20*20,x1,20): X=int((x-x0)*sc); cv2.line(q,(X,0),(X,7 if x%100 else 16),(0,255,255),1); cv2.putText(q,str(x),(X+2,12),0,.35,(0,255,255),1)
    for y in range((y0+19)//20*20,y1,20): Y=int((y-y0)*sc); cv2.line(q,(0,Y),(7 if y%100 else 16,Y),(0,255,255),1); cv2.putText(q,str(y),(2,Y-2),0,.35,(0,255,255),1)
    return q
t=s.find(3,0,4)[0]; c,a=s.draw(t,0,1); T=place(c[0],a[0],t); N=np.load(W_+'new_4.npy'); f=cv2.warpAffine(N,F[3,4],(560,680),flags=cv2.INTER_AREA); o=(f[...,:3]+BG*(1-f[...,3:]/255)).clip(0,255).astype(np.uint8)[...,::-1]; u=flat(T); mix=np.dstack([u[...,1],o[...,1],o[...,1]])
cv2.imwrite('/dev/shm/t/fit4b.png',np.hstack([grid(o,150,40,460,440,2.6),grid(mix.copy(),150,40,460,440,2.6)]))
