# every drawing of the film that the turn uses, with clean lines: /dev/shm/t/clean/<k>_<f>.npy (premultiplied canvas, uint8)
import sys,os,time; sys.argv=['x']
from clean60 import twice
import numpy as np,cv2
from paths import at
O='/dev/shm/t/clean/'; os.makedirs(O,exist_ok=True); BG=np.float32([96,98,110])
Z=[(0,0),(0,113),(2,0),(3,1),(3,118)]+[(1,f) for f in (3,5,7,9,11,13)]+[(0,f) for f in (99,101,103,105,107)]+[(3,f) for f in (9,11,13,15,17,19,21,23,25)]+[(2,f) for f in (105,103,101,99,97,95,93,91)]
for z in Z:
    p=O+'%d_%d.npy'%z
    if os.path.exists(p): continue
    t=time.time(); a=at(*z); al=a[...,3]; ys,xs=np.nonzero(al>4); y0,y1,x0,x1=max(0,ys.min()-12),min(680,ys.max()+13),max(0,xs.min()-12),min(560,xs.max()+13); f=(a[...,:3]+BG*(1-a[...,3:]/255)).clip(0,255)[y0:y1,x0:x1]; q=twice(f); s=cv2.resize(q,(x1-x0,y1-y0),interpolation=cv2.INTER_AREA); k=al[y0:y1,x0:x1,None]/255; c=((s-BG*(1-k))).clip(0,None); c=np.minimum(c,255*k); o=np.zeros((680,560,4),np.float32); o[y0:y1,x0:x1]=np.dstack([c,al[y0:y1,x0:x1]]); np.save(p,o.round().clip(0,255).astype(np.uint8)); print(z,'%.1f s'%(time.time()-t),flush=True)
