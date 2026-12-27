"in-between pictures that fell apart are made anew from their neighbours: fix.py part2/x.mp4 …"
import sys,os
from render import *
import halves as Q
g=lambda p:cv2.GaussianBlur(cv2.resize(p,(320,240),interpolation=3).astype(np.float32),(0,0),2); K=np.ones((9,9)); Q.DARK=0
for f in sys.argv[1:]:
    v=cv2.VideoCapture(f); o=f[:-4]+'_fix'; p=writer(o); a=v.read()[1]; p.stdin.write(a.tobytes()); n=0; tot=1
    while 1:
        ok,h=v.read()
        if not ok: break
        ok,b=v.read()
        if not ok: p.stdin.write(h.tobytes()); tot+=1; break
        A,B,C=g(a),g(h),g(b); hi=np.maximum(cv2.dilate(A,K),cv2.dilate(C,K)); lo=np.minimum(cv2.erode(A,K),cv2.erode(C,K)); e=np.maximum(np.maximum(B-hi,lo-B),0).max(2)
        if (e>8).mean()>.0008: h=Q.half(a,b)[0]; n+=1
        p.stdin.write(h.tobytes()); p.stdin.write(b.tobytes()); a=b; tot+=2
    done(p,o); os.replace(o+'.mp4',f); print(f,n,'of',tot,flush=True)
