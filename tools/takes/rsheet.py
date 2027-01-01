"rsheet.py film out.jpg [first last [every [x0 y0 x1 y1 [columns]]]]: a film as rows of pictures"
import sys,cv2,numpy as np
a=sys.argv[1:]; c=cv2.VideoCapture(a[0]); F=[]
while True:
    ok,f=c.read()
    if not ok: break
    F.append(f)
i0,i1=(int(a[2]),int(a[3])) if len(a)>3 else (0,len(F)); i1=min(i1,len(F)); ev=int(a[4]) if len(a)>4 else max(1,(i1-i0)//30); x0,y0,x1,y1=[int(v) for v in a[5:9]] if len(a)>8 else (0,0,F[0].shape[1],F[0].shape[0]); n=int(a[9]) if len(a)>9 else max(1,min(8,2000//(x1-x0)))
R=[]
for i in range(i0,i1,ev): q=F[i][y0:y1,x0:x1].copy(); cv2.putText(q,str(i),(5,15),0,.5,(0,255,255),1); R.append(q)
while len(R)%n: R.append(np.zeros_like(R[0]))
I=np.vstack([np.hstack(R[k:k+n]) for k in range(0,len(R),n)]); s=min(1.,2000/I.shape[1]); I=cv2.resize(I,None,fx=s,fy=s,interpolation=cv2.INTER_AREA) if s<1 else I
cv2.imwrite(a[1],I,[1,88]); print(len(F),I.shape)
