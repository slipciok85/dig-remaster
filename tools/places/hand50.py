"place 50, the hand with the staff, and place 87, the green openings: from the sheet /tmp/two.png -> hd/50.png, hd/87.png (444 x 200 of the game, six times)"
import cv2,numpy as np,pickle
S=cv2.imread('/tmp/two.png').astype(np.float32); F=6; W,H=444*F,200*F; bl=lambda a,s:cv2.GaussianBlur(a,(0,0),s); g=lambda a:cv2.cvtColor(a.clip(0,255).astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.float32)
norm=lambda a:(a-bl(a,14))/(np.sqrt(bl((a-bl(a,14))**2,14))+6)
def place(N,O):
    'roughly: how large the picture was painted, and where; from the middle part of the old one'
    D=8; n=norm(bl(g(cv2.resize(N,None,fx=1/D,fy=1/D,interpolation=cv2.INTER_AREA)),1.)).astype(np.float32); o=cv2.resize(O,None,fx=1/D,fy=1/D,interpolation=cv2.INTER_AREA); h,w=o.shape[:2]; x0,x1,y0,y1=int(w*.25),int(w*.75),int(h*.1),int(h*.8); best=(-1,)
    for sx in np.arange(.9,1.36,.02):
        for sy in (sx,sx*.95,sx*1.05,1.):
            t=cv2.resize(norm(bl(g(o),1.))[y0:y1,x0:x1],(int((x1-x0)*sx),int((y1-y0)*sy))).astype(np.float32)
            if t.shape[0]>n.shape[0] or t.shape[1]>n.shape[1]: continue
            _,v,_,p=cv2.minMaxLoc(cv2.matchTemplate(n,t,cv2.TM_CCOEFF_NORMED))
            if v>best[0]: best=(v,sx,sy,p[0]*D-x0*D*sx,p[1]*D-y0*D*sy)
    print('found %.2f scale %.2f %.2f at %.0f %.0f'%best); return np.float32([[best[1],0,best[3]],[0,best[2],best[4]]])
def fit(N,O,z=.25):
    M=place(N,O); cc=0; seen=cv2.warpAffine(np.ones(N.shape[:2],np.uint8),M,(O.shape[1],O.shape[0]),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
    for z,s in ((.125,2.),(.25,1.6),(.5,1.6)):
        K=M.copy().astype(np.float32); K[:,2]*=z; a,b=[norm(bl(g(cv2.resize(q,None,fx=z,fy=z,interpolation=cv2.INTER_AREA)),s)) for q in (N,O)]; cc,K=cv2.findTransformECC(b,a,K,cv2.MOTION_AFFINE,(3,100,1e-6),cv2.resize(seen,(b.shape[1],b.shape[0]),interpolation=cv2.INTER_NEAREST),5); M=K.copy(); M[:,2]/=z
    print('ecc %.3f'%cc,np.round(M,3).tolist()); fit.M=M; return cv2.warpAffine(N,M,(O.shape[1],O.shape[0]),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT)
up=lambda r:cv2.resize(r.astype(np.float32),(r.shape[1]*F,r.shape[0]*F),interpolation=cv2.INTER_CUBIC)
def colours(N,O,wide=11*F,near=3*F,k=.85): # the light and the colours of 1995
    n,o=[cv2.cvtColor((q/255).astype(np.float32).clip(0,1),cv2.COLOR_BGR2YCrCb) for q in (N,O)]; n[...,0]+=k*(bl(o[...,0],wide)-bl(n[...,0],wide)); n[...,1:]+=bl(o[...,1:],near)-bl(n[...,1:],near); return (cv2.cvtColor(n,cv2.COLOR_YCrCb2BGR)*255).clip(0,255)
# ---- 87
R=cv2.imread('/tmp/ref87.png'); O=up(R); N=fit(cv2.resize(cv2.imread('/tmp/green.png').astype(np.float32)[161:1999,220:3620],(W,H),interpolation=cv2.INTER_AREA),O); C=colours(N,O); inn=cv2.warpAffine(np.ones(N.shape[:2],np.uint8),fit.M,(W,H),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP); e=np.clip((cv2.distanceTransform(np.pad(inn,1),cv2.DIST_L2,5)[1:-1,1:-1]-8)/70,0,1); e=(e*e*(3-2*e))[...,None]; soft=cv2.resize(cv2.bilateralFilter(cv2.resize(R,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC),11,28,5),(W,H),interpolation=cv2.INTER_CUBIC).astype(np.float32); d=(g(C)-bl(g(C),14))[...,None]
cv2.imwrite('hd/87.png',(C*e+(soft+.5*d)*(1-e)).clip(0,255).astype(np.uint8))
# ---- 50: the hand from the large picture
R=cv2.imread('/tmp/ref50.png'); O=up(R); part=O[92*F:200*F,62*F:240*F]; h,w=part.shape[:2]; N=fit(cv2.resize(S[0:1339,2000:3840],(w,h),interpolation=cv2.INTER_CUBIC),part)
hsv=cv2.cvtColor(N.astype(np.uint8),cv2.COLOR_BGR2HSV); m=np.full((h,w),cv2.GC_PR_BGD,np.uint8); r=cv2.resize(R[92:200,62:240],(w,h),interpolation=cv2.INTER_NEAREST); bright=(r.max(2)>105); m[cv2.dilate(bright.astype(np.uint8),np.ones((31,31)))>0]=cv2.GC_PR_FGD; m[cv2.dilate(bright.astype(np.uint8),np.ones((91,91)))==0]=cv2.GC_BGD; m[cv2.erode(bright.astype(np.uint8),np.ones((9,9)))>0]=cv2.GC_FGD
# the staff is a straight band; where it is dark only its edges tell
import sys; sys.path.insert(0,'/home/claude/work/py'); q=pickle.load(open('/tmp/rod50.pkl','rb')) # pixels of the staff and of the hand in the game
rod,hand=[cv2.resize(a[92:200,0:178].astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST) for a in q]; k=lambda n:cv2.getStructuringElement(2,(n,n)); on=rod|hand; m[:]=cv2.GC_PR_BGD; m[on>0]=cv2.GC_PR_FGD; m[cv2.dilate(on,k(25))==0]=cv2.GC_BGD; m[cv2.erode(on,k(17))>0]=cv2.GC_FGD
cv2.grabCut(cv2.bilateralFilter(N.clip(0,255).astype(np.uint8),9,30,9),m,None,np.zeros((1,65)),np.zeros((1,65)),4,cv2.GC_INIT_WITH_MASK); a=((m==1)|(m==3)).astype(np.uint8); a=cv2.morphologyEx(cv2.morphologyEx(a,cv2.MORPH_OPEN,k(9)),cv2.MORPH_CLOSE,k(9)); a[-6:]=a[-7]; a=np.clip(bl(a.astype(np.float32),1.3),0,1)[...,None]
N=colours(N,part,9*F,4*F,.5)
# the sky behind it: soft clouds in the colours of 1995, with a little of the brush
free=np.ones((200,444),np.float32); free[92:200,62:240]=1-cv2.dilate((q[0]|q[1])[92:200,0:178].astype(np.uint8),np.ones((5,5))); b=bl(R.astype(np.float32)*free[...,None],3.2)/(bl(free,3.2)[...,None]+1e-3); far=bl(R.astype(np.float32)*free[...,None],14)/(bl(free,14)[...,None]+1e-3); t=np.clip(bl(free,3.2)*4,0,1)[...,None]; sky=cv2.resize(b*t+far*(1-t),(W,H),interpolation=cv2.INTER_CUBIC)
p=cv2.resize(S[0:1073,:900],(W//2,H),interpolation=cv2.INTER_CUBIC); d=g(p)-bl(g(p),10); d=np.hstack([d,d[:,::-1]]); sky+=.6*np.clip(d,-9,9)[...,None]
out=sky.copy(); v=out[92*F:200*F,62*F:240*F]; v[:]=v*(1-a)+N*a; cv2.imwrite('hd/50.png',out.clip(0,255).astype(np.uint8)); cv2.imwrite('/tmp/a50.png',(a*255).astype(np.uint8))
cv2.imwrite('/tmp/two2.jpg',np.hstack([cv2.resize(cv2.imread(f'hd/{i}.png'),(960,519),interpolation=cv2.INTER_AREA) for i in (50,87)]),[1,92])
