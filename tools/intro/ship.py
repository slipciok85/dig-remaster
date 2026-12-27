"the small shuttle in front of the Earth: calm land from part2/, the ship itself from the first painting (part/), in-between pictures from the movement: ship.py 9|12"
import sys,glob
from render import *
import halves as Q
S={9:(2645,2846,[2645,2716,2774,2802,2831],[(2645,1105,549,25,22),(2660,1074,541,45,36),(2690,1010,541,55,45),(2710,963,541,62,50),(2730,925,541,72,55),(2770,859,541,95,75),(2790,825,531,118,92),(2805,802,544,139,110),(2815,786,542,166,132),(2825,772,554,198,170),(2835,754,572,248,223),(2844,729,618,330,330),(2846,722,632,360,365)],9999),
12:(3392,3538,[3392,3440,3493,3519],[(3392,581,378,12,10),(3400,573,391,17,13),(3410,562,417,26,19),(3430,541,460,33,26),(3450,526,512,44,36),(3470,510,566,60,46),(3500,495,628,125,86),(3510,494,650,155,116),(3520,495,672,246,176),(3538,495,700,700,700)],3520)}
Y_,X_=np.mgrid[0:H,0:W].astype(np.float32)
def run(k):
    a0,a1,st,B,full=S[k]; B=np.float64(B); at=lambda t:[np.interp(t,B[:,0],B[:,c]) if c<3 else np.exp(np.interp(t,B[:,0],np.log(B[:,c]))) for c in (1,2,3,4)]; Q.DARK=0
    def old(i): f=[s for s in st if s<=i][-1]; v=cv2.VideoCapture(f'part/{k:02d}_{f:04d}.mp4'); v.set(1,2*(i-f)); return v.read()[1]
    last=None
    for j,s in enumerate(st):
        e=(st+[a1])[j+1]; v=cv2.VideoCapture(f'part2/{k:02d}_{s:04d}.mp4'); out=f'part2/{k:02d}b_{s:04d}'; p=writer(out)
        for i in range(s,e):
            A=old(i) if last is None else last; N=old(i+1) if i+1<a1 else None; last=N
            for h in (0,1):
                ok,n=v.read(); t=i+h/2; cx,cy,hw,hh=at(t); al=np.clip((t-full+4)/4,0,1); r=np.hypot((X_-cx)/(hw*1.7+18),(Y_-cy)/(hh*1.7+18)); m=np.clip((1.18-r)/.18,0,1); m=m*m*(3-2*m); m=np.maximum(m,al)[...,None]
                if h==0 or N is None: q=A
                else:
                    if al>0: x0,y0,w_,h_=0,0,W,H
                    else: w_=int(min(max(320,hw*4.4),W))//4*4; h_=int(min(max(256,hh*4.4),H))//4*4; x0=int(np.clip(cx-w_/2,0,W-w_)); y0=int(np.clip(cy-h_/2,0,H-h_))
                    Q.W,Q.H=w_,h_; Q.X,Q.Y=X_[:h_,:w_],Y_[:h_,:w_]; Q.SIZES=((320,256),(640,480)) if w_>400 else ((320,256),); g,_,_=Q.half(A[y0:y0+h_,x0:x0+w_],N[y0:y0+h_,x0:x0+w_]); q=n.copy() if ok else A.copy(); q[y0:y0+h_,x0:x0+w_]=g
                if not ok: n=q
                p.stdin.write((n*(1-m)+q*m+.5).clip(0,255).astype(np.uint8).tobytes())
        done(p,out); print(out,flush=True)
if __name__=='__main__': run(int(sys.argv[1]))
