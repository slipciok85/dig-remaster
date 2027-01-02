# the figures of the new film, cut out: fig(k,i) = figure k (0..4) in frame i, premultiplied rgba float, with its place
import cv2,numpy as np
from cutsheet import cutgreen
W_='/home/claude/work/suitpack/'
def frames():
    c=cv2.VideoCapture(W_+'act_suits_turn60.mp4'); F=[]
    while True:
        ok,f=c.read()
        if not ok: break
        F.append(f[...,::-1].copy())
    return F
F=frames(); BGR=[np.median(f[:24].reshape(-1,3),0) for f in F]
def fig(k,i,pad=12):
    f=F[i].astype(np.float32); m=cutgreen(f,BGR[i].astype(np.float32)); a=(m[...,3]>100).astype(np.uint8); n,l,st,ce=cv2.connectedComponentsWithStats(a,connectivity=8); big=sorted([j for j in range(1,n) if st[j,4]>15000],key=lambda j:ce[j,0]); assert len(big)==5,(i,len(big)); j=big[k]; z=l==j
    for q in range(1,n):
        if q not in big and st[q,4]>12 and min(range(5),key=lambda r:abs(ce[big[r],0]-ce[q,0]))==k: z|=l==q
    z=cv2.dilate(z.astype(np.uint8),np.ones((5,5),np.uint8))>0; ys,xs=np.nonzero(z); x0,x1,y0,y1=max(0,xs.min()-pad),min(1536,xs.max()+pad),max(0,ys.min()-pad),min(672,ys.max()+pad); return (m*z[...,None])[y0:y1,x0:x1],x0,y0
if __name__=='__main__':
    print(len(F),BGR[0],BGR[60]); B=np.float32([96,98,110])
    for k in range(5):
        R=[]
        for i in range(0,124,6):
            q,x,y=fig(k,i); o=np.zeros((620,300,4),np.float32); h,w=q.shape[:2]; c=150-w//2; o[y-40:y-40+h,max(0,c):max(0,c)+w]=q[:,:300]; o=(o[...,:3]+B*(1-o[...,3:]/255)).clip(0,255).astype(np.uint8)[...,::-1].copy(); cv2.putText(o,str(i),(6,22),0,.7,(0,255,255),2); R.append(o[:380])
        while len(R)%11: R.append(R[0]*0)
        cv2.imwrite('/dev/shm/t/take%d.jpg'%k,cv2.resize(np.vstack([np.hstack(R[:11]),np.hstack(R[11:])]),None,fx=.56,fy=.56,interpolation=cv2.INTER_AREA),[1,90])
