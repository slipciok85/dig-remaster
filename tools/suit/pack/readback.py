import sys; sys.path.insert(0,'/home/claude/dig-page/tools/takes/lips')
import numpy as np,cv2
from takes import *
BG=np.float32([96,98,110]); T=Takes('/dev/shm/t/takes_new.dat'); O=Takes('/dev/shm/g/DigRemaster-linux/data/takes.dat'); R=[]
f=lambda c,a:(c*(a[...,None]/255.)+BG*(1-a[...,None]/255.)).clip(0,255).astype(np.uint8)[...,::-1]
for a,b in zip(T.T,O.T): assert all(a[k]==b[k] for k in ('person','kind','sight','n','w','h','x0','y0','at')) and np.array_equal(a['J'],b['J']) and np.array_equal(a['deg'],b['deg'])
for i in (169,170,171,172,173,72,73,74,75,76,247,248,249,250,251,412):
    t=T.T[i]; n=t['n']; L=[]
    for j in [int(v) for v in np.linspace(3,n-4,7)]:
        c,a=T.draw(t,j,j+1); x=f(c[0],a[0]).copy(); x=cv2.copyMakeBorder(x,0,max(0,616-x.shape[0]),0,max(0,488-x.shape[1]),cv2.BORDER_CONSTANT,value=(110,98,96))[:616,:488]; cv2.putText(x,'%d/%d'%(i,j),(6,24),0,.8,(0,255,255),2); L.append(x)
    R.append(np.hstack(L))
for k in range(0,16,4): cv2.imwrite('/dev/shm/t/rb%d.jpg'%(k//4),cv2.resize(np.vstack(R[k:k+4]),None,fx=.56,fy=.56,interpolation=cv2.INTER_AREA),[1,91])
