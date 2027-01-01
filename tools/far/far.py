"""far.png (ElevenLabs, four things in one picture) -> dig-far.png: 2 x 2 cells of 512 x 256, each filled by one of them"""
import cv2,numpy as np
from scipy import ndimage as nd
a=cv2.imread('/home/claude/work/far/far.png',-1).astype(np.float32); A=np.where(a[...,3]<10,0,a[...,3]); P=np.dstack([a[...,:3]*A[...,None]/255,A])
L,n=nd.label(cv2.dilate((A>24).astype(np.uint8),np.ones((13,13),np.uint8))); obj=nd.find_objects(L); S=nd.sum(A>24,L,range(1,n+1)); I=sorted(np.argsort(-S)[:4],key=lambda i:((obj[i][0].start+obj[i][0].stop)//2>360,(obj[i][1].start+obj[i][1].stop)//2)); FILL=((.92,.55,0),(.90,.70,0),(.90,.94,1),(.90,.90,0)); W=(38,22,46,24); out=np.zeros((512,1024,4),np.float32); H=[]
for k,i in enumerate(I):
    m=(L==i+1)[...,None]; q=P*m; ys,xs=np.nonzero(q[...,3]>6); y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1; q=q[y0:y1,x0:x1]; bh,bw=q.shape[:2]; fx,fy,foot=FILL[k]; w,h=int(512*fx),int(256*fy); r=cv2.resize(q,(w,h),interpolation=cv2.INTER_AREA); cx=(512-w)//2; cy=256-h-2 if foot else (256-h)//2; X,Y=(k%2)*512,(k//2)*256; out[Y+cy:Y+cy+h,X+cx:X+cx+w]=r; H.append(W[k]*(bh/fy)/(bw/fx)/1.2); print(k,bw,bh,'half %.1f x %.1f'%(W[k],H[-1]))
al=out[...,3:]; out[...,1]=np.minimum(out[...,1],(out[...,0]+out[...,2])*.5*1.0) # nothing green is left of what was behind them
o=np.dstack([np.where(al>0,out[...,:3]*255/np.maximum(al,1),0),al]).clip(0,255).round().astype(np.uint8); cv2.imwrite('/home/claude/work/testdata/dig-far.png',o,[cv2.IMWRITE_PNG_COMPRESSION,9]); bg=np.full((512,1024,3),(150,110,120),np.float32); cv2.imwrite('/tmp/far.jpg',bg*(1-al/255)+out[...,:3])
