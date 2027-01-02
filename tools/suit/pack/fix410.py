# the red cross on his shoulder in film 410, drawings 45..58: white cloth there
from claw import *
t=s.T[410]; C,A=s.draw(t,36,60); AT={47:(362,117),48:(364,117),49:(368,114),50:(375,112),51:(378,110),52:(375,110),53:(370,110),54:(366,111),55:(363,112),56:(358,113)}; L=[]; D=[]
h,w=A.shape[1:]; X,Y=np.meshgrid(np.arange(w),np.arange(h))
for j in range(24):
    i=36+j; q=prem(C[j],A[j]); k=min(AT,key=lambda z:abs(z-i)); x,y=AT[k]
    if 45<=i<=58: inside=(((X-x)**2+(Y-y)**2<24**2)*(np.abs(Y-y)<13)).astype(np.float32); z=nored(q,inside); L.append(np.hstack([f[70:160,310:430] for f in ((q[...,:3]+BG*(1-q[...,3:]/255)),(z[...,:3]+BG*(1-z[...,3:]/255)))])); q=z
    D.append(straight(q))
cv2.imwrite('/dev/shm/t/f410.png',cv2.resize(np.vstack([np.hstack(L[k:k+7]) for k in (0,7)]).clip(0,255).astype(np.uint8)[...,::-1],None,fx=1.2,fy=1.2,interpolation=cv2.INTER_CUBIC))
if len(sys.argv)>1 and sys.argv[1]=='write':
    from rest60 import pack_
    pickle.dump({3:pack_(np.stack(D[:12])),4:pack_(np.stack(D[12:]))},open(W_+'dozens_410.pkl','wb')); print('written')
