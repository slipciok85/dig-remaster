# the new sheet laid over the drawings of the game: one affine map (two sizes, two shifts) for each view and person
from suitlib import *
import pickle
W_='/home/claude/work/suitpack/'
def grey(q): k=q[...,3:]/255; return ((q[...,:3]*k+110*(1-k))@np.float32((.3,.5,.2))).astype(np.float32)
def greyp(q): return (q[...,:3]@np.float32((.3,.5,.2))+110*(1-q[...,3]/255)).astype(np.float32)
def box_(a): ys,xs=np.nonzero(a>127); return xs.min(),ys.min(),xs.max()+1,ys.max()+1
def fit(T,N,mask=None,sig=2.0):
    "map from the sheet's figure N (premultiplied) to the canvas of T"
    A,B=box_(T[...,3]),box_(N[...,3]); sx,sy=(A[2]-A[0])/(B[2]-B[0]),(A[3]-A[1])/(B[3]-B[1]); M=np.float32([[sx,0,A[0]-B[0]*sx],[0,sy,A[1]-B[1]*sy]]); H,W=T.shape[:2]; best=None
    b=lambda q,s_:cv2.GaussianBlur(q,(0,0),s_)
    f=cv2.warpAffine(N,M,(W,H),flags=cv2.INTER_AREA); m=np.full((H,W),255,np.uint8) if mask is None else mask
    Q=np.eye(2,3,dtype=np.float32)
    for s_ in (5,sig):
        cc,Q=cv2.findTransformECC(b(grey(T),s_),b(greyp(f),s_),Q,cv2.MOTION_AFFINE,(3,300,1e-6),m,3)
    I=cv2.invertAffineTransform(Q); I[0,1]=I[1,0]=0; R=(np.vstack([I,[0,0,1]])@np.vstack([M,[0,0,1]]))[:2].astype(np.float32); return cc,R
if __name__=='__main__':
    out={}
    for p in (3,4,5):
        row=[]
        for v in range(5):
            t=s.find(p,0,v)[0]; c,a=s.draw(t,0,1); T=place(c[0],a[0],t); N=np.load(W_+'new_%d.npy'%v); cc,M=fit(T,N); out[p,v]=M; f=cv2.warpAffine(N,M,(T.shape[1],T.shape[0]),flags=cv2.INTER_AREA); print(p,v,'%.3f'%cc,np.round(M,3).tolist())
            o=(f[...,:3]+BG*(1-f[...,3:]/255)).clip(0,255).astype(np.uint8)[...,::-1]; u=flat(T); mix=np.dstack([u[...,1],o[...,1],o[...,1]]); row.append(mix[30:660,40:520])
        cv2.imwrite('/dev/shm/t/fit%d.jpg'%p,np.hstack(row),[1,92])
    pickle.dump(out,open(W_+'fit.pkl','wb'))
