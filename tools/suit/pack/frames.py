# first and last picture of the film of the turn
from fitsheet import *
F=pickle.load(open(W_+'fit.pkl','rb')); G=np.float32([2,173,67]); W,H=2688,1152; A,B=1.2/.965,1.2/.788
def sheet(views,out):
    o=np.tile(G,(H,W,1)).astype(np.float32)
    for k,v in enumerate(views):
        M=F[3,v]; q=np.load(W_+'key_%d.npy'%v); cx=W/5*(k+.5); T=np.float32([[M[0,0]*A,0,cx+(M[0,2]-300)*A],[0,M[1,1]*B,576+(M[1,2]-345)*B]]); f=cv2.warpAffine(q,T,(W,H),flags=cv2.INTER_CUBIC).clip(0,255); a=f[...,3:]/255; o=o*(1-a)+f[...,:3]; ys,xs=np.nonzero(f[...,3]>128); print(out,k,v,'x %d..%d of %d..%d y %d..%d'%(xs.min(),xs.max(),W/5*k,W/5*(k+1),ys.min(),ys.max()))
    o=o.clip(0,255).round().astype(np.uint8)[...,::-1]; cv2.imwrite(W_+out,o,[cv2.IMWRITE_PNG_COMPRESSION,9]); return o
a=sheet((0,1,2,3,3),'obrot_start.png'); b=sheet((1,2,3,4,4),'obrot_koniec.png'); cv2.imwrite('/dev/shm/t/frames.jpg',cv2.resize(np.vstack([a,b]),None,fx=.65,fy=.65,interpolation=cv2.INTER_AREA),[1,92])
