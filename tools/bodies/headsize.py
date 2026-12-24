# how large the heads of a sheet are against the first sheet
import sys; who=sys.argv[1]; ks=range(int(sys.argv[2]),int(sys.argv[3])); sys.argv=['x']
from troupe import *
R=[]
for r in(5,0,12,10,15,19,4,6,60,65,84 if who=='brink' else 3):
    q,rx,ry=ref(who,r); z=1/FS(who,r); t=q[ry:ry+52,max(0,rx+2):rx+62]; g=t[...,:3]+np.float32([112,72,100])*(1-t[...,3:]/255); R.append((r,cv2.resize(g.astype(np.float32),None,fx=z,fy=z,interpolation=cv2.INTER_AREA)))
for k in ks:
    q=src(who,k); g=(q[...,:3]+np.float32([112,72,100])*(1-q[...,3:]/255)).astype(np.float32); g=cv2.copyMakeBorder(g,20,20,20,20,cv2.BORDER_CONSTANT,value=(112,72,100)); b=[]
    for r,t in R:
        for m in(0,1):
            tt=t[:,::-1] if m else t
            for s in np.arange(.82,1.09,.02):
                u=cv2.resize(tt,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
                if u.shape[0]>g.shape[0] or u.shape[1]>g.shape[1]: continue
                b.append((cv2.matchTemplate(g,u,cv2.TM_CCOEFF_NORMED).max(),round(s,2),r,m))
    b.sort(reverse=True); print(k,[(round(float(v),2),s,r) for v,s,r,m in b[:3]],np.where(q[...,3].max(1)>127)[0].size)
