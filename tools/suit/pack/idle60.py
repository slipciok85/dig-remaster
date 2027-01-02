# the films at rest: the new pack behind (or before) the old drawings of him. rest_<p>_<v>.npz (straight colours, canvas)
from heads60 import *
import contour as CT
from put60 import prem,straight
F=pickle.load(open(W_+'fit.pkl','rb')); TR=pickle.load(open(W_+'track.pkl','rb')); H,W=680,560
def key(p,v): return cv2.warpAffine(np.load(W_+'key_%d.npy'%v),F[p,v],(W,H),flags=cv2.INTER_AREA).clip(0,255)
def tone(p,v,n,O):
    "the greys of the sheet become those of the film of this person"
    ok=(O[...,3]>250)&(n[...,3]>250); ok=cv2.erode(ok.astype(np.uint8),np.ones((5,5),np.uint8))>0; f=cv2.GaussianBlur(n[...,:3],(0,0),1.5); o=cv2.GaussianBlur(O[...,:3],(0,0),1.5); gx=lambda q:np.abs(cv2.Sobel(q.mean(2),cv2.CV_32F,1,0))+np.abs(cv2.Sobel(q.mean(2),cv2.CV_32F,0,1)); ok&=(gx(f)<14)&(gx(o)<14)&(np.ptp(f,2)<34)&(np.ptp(o,2)<34); ok[:180]=False; K=[]
    for k in range(3):
        x,y=f[ok][:,k],o[ok][:,k]
        for _ in range(6): a,b=np.polyfit(x,y,1); r=np.abs(a*x+b-y); g=r<max(5,np.percentile(r,75)); x,y=x[g],y[g]
        K.append((a,b))
    return np.float32(K)
def toned(n,K):
    k=np.maximum(n[...,3:]/255,1e-3); c=n[...,:3]/k; g=np.clip((46-np.ptp(c,2))/16,0,1)[...,None]; c=((c*K[:,0]+K[:,1])*g+c*(1-g)).clip(0,255); return np.dstack([c*k,n[...,3]]).astype(np.float32)
def poly(P,soft=.7,grow=0):
    m=np.zeros((H*2,W*2),np.uint8); cv2.fillPoly(m,[np.round(np.array(P,float)*2*16).astype(np.int32)],255,cv2.LINE_AA,4); m=cv2.resize(m,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    return cv2.GaussianBlur(m,(0,0),soft) if soft else m
def mat(tr): # of the follower: shift and turn against the first drawing, about the corner of its region
    return tr
def over(d,s_,m=1.0): s_=s_*(m[...,None] if np.ndim(m) else m); return d*(1-s_[...,3:]/255)+s_
def smoothed(M,k=2.0):
    "M n x 2 x 3: the same way without trembling"
    x=np.arange(-6,7); w=np.exp(-x*x/2/k/k); w/=w.sum(); q=np.pad(M.reshape(len(M),6),((6,6),(0,0)),'edge'); return np.stack([np.convolve(q[:,i],w,'valid') for i in range(6)],1).reshape(-1,2,3).astype(np.float32)
def follow(O,mask,sig=1.2,it=60):
    "where the part of the first drawing under the mask is in each of them: 2 x 3, from there to here"
    ys,xs=np.nonzero(mask); x0,y0,x1,y1=max(0,xs.min()-4),max(0,ys.min()-4),xs.max()+5,ys.max()+5; b=lambda a:cv2.GaussianBlur(a,(0,0),sig); T=b(greyp(O[0]))[y0:y1,x0:x1]; mk=(mask[y0:y1,x0:x1]>0).astype(np.uint8)*255; n=len(O); R=[None]*n; cc=np.zeros(n)
    def go(order,M):
        for i in order:
            g=b(greyp(O[i])); g=cv2.copyMakeBorder(g,40,40,40,40,cv2.BORDER_CONSTANT,value=110)
            try: cc[i],N=cv2.findTransformECC(T.T if False else T,g,M.copy(),cv2.MOTION_EUCLIDEAN,(3,it,1e-5),None,1)
            except cv2.error: N=M; cc[i]=0
            M=N; R[i]=N.copy()
    M=np.float32([[1,0,x0+40],[0,1,y0+40]]); h=n//2; go(range(0,h+1),M); go(range(n-1,h,-1),M); out=[]
    for N in R: A=np.vstack([N,[0,0,1]])@np.array([[1,0,-x0],[0,1,-y0],[0,0,1.]]); A[0,2]-=40; A[1,2]-=40; out.append(A[:2])
    return np.array(out),cc
