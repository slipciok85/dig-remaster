"far.png: the asteroid and the shuttle as they are painted in their own places, small; where the sky is in the places out in space; a nebula"
import cv2,numpy as np
H='/home/claude/work/plate/hd/'; P=cv2.imread(H+'2.png'); el=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n)); S4=4
def poly(sh,L,col=255):
    m=np.zeros(sh,np.uint8); cv2.fillPoly(m,[np.round(np.array(L,float)*16).astype(np.int32)],col,cv2.LINE_AA,4); return m
def fit(q,a,n=512,m=14): # RGBA picture in the middle of a square; its size in pixels of the source
    ys,xs=np.where(a>20); y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1; q=np.dstack([q*(a[...,None]/255.),a]).astype(np.float32)[y0:y1,x0:x1]; k=(n-2*m)/max(q.shape[:2]); q=cv2.resize(q,None,fx=k,fy=k,interpolation=cv2.INTER_AREA); o=np.zeros((n,n,4),np.float32); y,x=(n-q.shape[0])//2,(n-q.shape[1])//2; o[y:y+q.shape[0],x:x+q.shape[1]]=q; return o,(x0,y0,x1,y1)
# the picture is 6 x 6 to the pixel of the game, which is .8333 as wide as high
sq=lambda i:cv2.resize(i,None,fx=.8333,fy=1.,interpolation=cv2.INTER_AREA)
# asteroid
A=sq(P)[:,3480:4760].copy(); g=cv2.GaussianBlur(A,(0,0),4).astype(int); on=((g.max(2)>17)).astype(np.uint8); on[:,:60]=0; hsv=cv2.cvtColor(A,cv2.COLOR_BGR2HSV); vio=(hsv[...,0]>112)&(hsv[...,1]>90); on[1095:]=0; on=cv2.morphologyEx(on,cv2.MORPH_OPEN,el(9)); nl,lb,st,_=cv2.connectedComponentsWithStats(cv2.dilate(on,el(31))); big=lb==1+np.argmax(st[1:,4]); pts=np.argwhere(on*big)[:,::-1]; hull=cv2.convexHull(pts.astype(np.int32)); m=np.zeros(A.shape[:2],np.uint8); cv2.fillPoly(m,[hull],255,cv2.LINE_AA)
edge=cv2.morphologyEx(((g.max(2)>17)&(m>0)).astype(np.uint8),cv2.MORPH_CLOSE,el(161))*255; m=cv2.morphologyEx(m,cv2.MORPH_OPEN,el(61)); m=cv2.GaussianBlur(np.minimum(m,cv2.GaussianBlur(edge,(0,0),3)),(0,0),2); yy,xx=np.mgrid[:A.shape[0],:A.shape[1]]; low_=np.clip((1-np.hypot((xx-660)/600.,(yy-540)/562.))*150+.5,0,1); m=np.where(yy>700,m*low_,m).astype(np.uint8); am_=m.copy(); ast,box=fit((A.astype(np.float32)*1.3).clip(0,255),m); abox=box
# shuttle: the painting of the game itself, and around it what its frame cuts off, drawn on from it and laid exactly onto it
W=cv2.imread('whole.png'); M2=np.float64([[6.79748348e-01,1.48589051e-02,3.54229448e+02],[2.56015086e-04,7.20411809e-01,1.22646508e+02]]) # .5 of the squared picture -> whole
U,Lf=420,560; B=sq(P)[:,:1980]; h,w=B.shape[:2]; Hc,Wc=h+U+760,w+Lf+60; F=np.vstack([M2,[0,0,1]])@np.diag([.5,.5,1.])@np.float64([[1,0,-Lf],[0,1,-U],[0,0,1]]); big=cv2.warpAffine(W,F[:2],(Wc,Hc),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP)
# the bend that is left between the two, carried on beyond the frame only a little
bd=np.load('bend.npy'); Yc,Xc=np.mgrid[:Hc,:Wc].astype(np.float32); xa=((Xc-Lf)*.5); ya=((Yc-U)*.5); xq=xa.clip(-12,992); yq=ya.clip(-12,610); T_=[(p,q) for p in range(4) for q in range(4-p)]; dx=sum((xq/500.)**p*(yq/300.)**q*bd[k,0] for k,(p,q) in enumerate(T_)); dy=sum((xq/500.)**p*(yq/300.)**q*bd[k,1] for k,(p,q) in enumerate(T_))
xa2,ya2=xa+dx-32.*np.clip((44-ya)/20,0,1)*((xa>60)&(xa<330)),ya+dy; mx=np.float32(M2[0,0]*xa2+M2[0,1]*ya2+M2[0,2]); my=np.float32(M2[1,0]*xa2+M2[1,1]*ya2+M2[1,2]); big=cv2.remap(W,mx,my,cv2.INTER_CUBIC)
g=cv2.GaussianBlur(W,(0,0),.8).max(2); s_=cv2.morphologyEx((g>14).astype(np.uint8),cv2.MORPH_CLOSE,el(21)); ct,_=cv2.findContours(s_,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); m=np.zeros(g.shape,np.uint8); cv2.drawContours(m,[max(ct,key=cv2.contourArea)],-1,255,-1); m=cv2.erode(m,el(3)); m=cv2.GaussianBlur(cv2.remap(m,mx,my,cv2.INTER_LINEAR),(0,0),2)
own=np.zeros((Hc,Wc),np.float32); own[U:U+h,Lf:Lf+w]=1; e=np.minimum(np.minimum(np.arange(Hc)[:,None]-U,U+h-1-np.arange(Hc)[:,None])/70.,(np.arange(Wc)[None]-Lf)/70.).clip(0,1); e[U-1:U+70][:]=np.minimum(1,(np.arange(Hc)[U-1:U+70,None]-U).clip(0)/40.)*np.clip((np.arange(Wc)[None]-Lf)/70.,0,1); own*=e.astype(np.float32); C=big.astype(np.float32); C[U:U+h,Lf:Lf+w]=C[U:U+h,Lf:Lf+w]*(1-own[U:U+h,Lf:Lf+w,None])+B*own[U:U+h,Lf:Lf+w,None]
shu,box=fit(C,m,1024,24); x0,y0,x1,y1=box; H_=max(y1-y0,x1-x0)*1024/(1024-48)/2; print('shuttle middle %.3f %.3f half %.3f'%(((x0+x1)/2-Lf)/5.,((y0+y1)/2-U)/6.,H_/6.)); 
x0,y0,x1,y1=abox; H_=max(y1-y0,x1-x0)*512/(512-28)/2; print('asteroid middle %.3f %.3f half %.3f'%((3480+(x0+x1)/2)/5.,(y0+y1)/2/6.,H_/6.))
O=np.zeros((1536,2048,4),np.float32); O[:512,:512]=ast; O[:1024,1024:]=shu
# nebula: clouds in clouds, blue to violet with a little teal, no hard edges
r=np.random.default_rng(7); fy=np.fft.fftfreq(512)[:,None]*512; fx=np.fft.fftfreq(1024)[None]*1024; F=np.hypot(fx/2,fy); F[0,0]=1
def cloud(p,lo=2): w=np.fft.fft2(r.normal(size=(512,1024)))/F**p*(F>=lo); v=np.fft.ifft2(w).real; return (v-v.mean())/v.std()
wx,wy=cloud(2.6),cloud(2.6); Y,X=np.mgrid[:512,:1024].astype(np.float32); wrap=lambda v,k:cv2.remap(np.tile(v.astype(np.float32),(3,3)),X+1024+np.float32(wx*k),Y+512+np.float32(wy*k),cv2.INTER_LINEAR)
a=wrap(cloud(1.75),34); b=wrap(cloud(1.9),40); d=wrap(cloud(1.55,4),26); s=lambda v,l,h:np.clip((v-l)/(h-l),0,1)**2*(3-2*np.clip((v-l)/(h-l),0,1))
dens=s(a,-.1,2.1)*(1-.55*s(d,.2,1.8)); hue=s(b,-1.,1.2)[...,None]; col=(np.float32((150,62,58))*(1-hue)+np.float32((118,40,96))*hue); teal=s(cloud(2.2),.8,2.4)[...,None]; col=col*(1-.5*teal)+np.float32((120,104,30))*.5*teal; neb=col*dens[...,None]+np.float32((255,190,190))*(s(a,1.5,3.2)*s(-d,-.2,1.6)*.35)[...,None]
O[512:1024,:1024,:3]=neb.clip(0,255); O[512:1024,:1024,3]=255
# where the sky is
Sh=cv2.cvtColor(P,cv2.COLOR_BGR2GRAY); m2=np.full((200,976),255,np.uint8)
sq2=cv2.resize(P,(1952,400),interpolation=cv2.INTER_AREA); g=cv2.GaussianBlur(sq2,(0,0),1.2).max(2); on=cv2.morphologyEx((g[:,:760]>40).astype(np.uint8),cv2.MORPH_OPEN,el(5)); on=np.pad(on,40,mode='edge'); on=cv2.morphologyEx(on,cv2.MORPH_CLOSE,el(41))[40:-40,40:-40]; nl,lb,st,_=cv2.connectedComponentsWithStats(on); on=(lb==1+np.argmax(st[1:,4])).astype(np.uint8); f=np.zeros_like(on); c,_=cv2.findContours(on,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(f,c,-1,1,-1); f=cv2.dilate(f,el(7))
big=np.zeros((400,1952),np.uint8); big[:,:760]=f*255
# the engines behind the pods are nearly black
cv2.fillPoly(big,[np.int32([(20,70),(110,30),(330,30),(330,130),(120,190),(40,190),(10,140)])],255)
A_=sq(P).shape; am=np.zeros((1200,A_[1]),np.uint8); y0,x0=0,3480; am[:,3480:4760]=globals()['am_']
big=np.maximum(big,cv2.resize(am,(1952,400),interpolation=cv2.INTER_AREA)); O[1024:1224,:976,:3]=255-cv2.resize(cv2.GaussianBlur(big,(0,0),1.5),(976,200),interpolation=cv2.INTER_AREA)[...,None]
for n in(4,5,6,7):
    q=cv2.resize(cv2.imread(H+f'{n}.png'),(888,400),interpolation=cv2.INTER_AREA).astype(np.float32); b_=cv2.GaussianBlur(cv2.medianBlur(q.clip(0,255).astype(np.uint8),9).astype(np.float32),(0,0),4); t=((b_.max(2)>13)|((b_[...,0]-b_[...,1])>5)).astype(np.uint8); nl,lb,st,_=cv2.connectedComponentsWithStats(t); t=(lb==1+np.argmax(st[1:,4])).astype(np.uint8); sky=1-t; nl,lb,st,_=cv2.connectedComponentsWithStats(sky); keep=np.zeros_like(sky)
    for k in range(1,nl):
        if st[k,4]>9000 and lb[:, 0 if n in(4,6) else -1].tolist().count(k)>40: keep[lb==k]=1
    keep=cv2.erode(keep,el(5)); y,x=(1224 if n<6 else 1374),(n&1)*512; O[y:y+150,x:x+444,:3]=cv2.resize(keep*255.,(444,150),interpolation=cv2.INTER_AREA)[...,None]; print(n,round(float(keep.mean()),2))
O[1024:,:,3]=255; im=O.clip(0,255).round().astype(np.uint8); cv2.imwrite('/home/claude/work/testdata/dig-space.png',im)
v=im[...,:3].astype(np.float32)+(255-im[...,3:])*.12; cv2.imwrite('/tmp/s.jpg',v)
