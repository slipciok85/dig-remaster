import sys; a=sys.argv[1:]; sys.argv=['x','202']
from cos import *
import cv2
c=int(a[0]); pal=palettes(rooms[c])[int(a[1])]; Z=int(a[2]); W=int(a[3]); H=int(a[4]); f=frames(c); st=max(1,len(f)//int(a[5])); T=[]
for i in range(0,len(f),st):
    on,idx=f[i]; C=np.full((H,W,3),(70,80,110),np.uint8); g=np.where(on[...,None],pal[idx],np.uint8([70,80,110])).astype(np.uint8); g=cv2.resize(g,None,fx=Z,fy=Z,interpolation=cv2.INTER_NEAREST)[:H,:W]; C[:g.shape[0],:g.shape[1]]=g; cv2.putText(C,f'{i} {on.shape[1]}x{on.shape[0]}',(2,H-4),0,.4,(255,255,0),1); T.append(C)
n_=2400//W; T+=[np.zeros_like(T[0])]*(-len(T)%n_); cv2.imwrite('/tmp/sut/s1.jpg',np.vstack([np.hstack(T[i:i+n_]) for i in range(0,len(T),n_)])[...,::-1])
