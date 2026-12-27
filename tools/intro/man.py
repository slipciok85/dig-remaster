"the desk from part2/, the man in his chair from the first painting (part/)"
from render import *
import halves as Q
Y_,X_=np.mgrid[0:H,0:W].astype(np.float32); Q.DARK=0; Q.SIZES=((256,384),); X0=960; Q.W,Q.H=W-X0,H; Q.X,Q.Y=X_[:,:W-X0],Y_[:,:W-X0]
v=cv2.VideoCapture('part/02_0352.mp4'); n=cv2.VideoCapture('part2/02_0352.mp4'); p=writer('part2/02b_0352'); A=v.read()[1]; R=[]
for i in range(352,472):
    v.read(); ok,N=v.read(); x=np.interp(i,[352,385,400,440,472],[1005,1040,1080,1105,1150])
    for u in (0,1):
        q=n.read()[1]; o=A[:,X0:] if u==0 or not ok else Q.half(A[:,X0:].copy(),N[:,X0:].copy())[0]; m=np.clip((X_[:,X0:]-x-u*.5)/45,0,1); m=(m*m*(3-2*m))[...,None]; q[:,X0:]=(q[:,X0:]*(1-m)+o*m+.5).astype(np.uint8); p.stdin.write(q.tobytes())
        if u and i in (365,400,415,440,455,468): R.append(cv2.resize(q,(800,600),interpolation=3))
    if ok: A=N
done(p,'part2/02b_0352'); cv2.imwrite('/tmp/c.jpg',np.vstack([np.hstack(R[:3]),np.hstack(R[3:])]))
