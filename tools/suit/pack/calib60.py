# from the film to the canvas: one map for each of the five columns, found where the film shows one of the key drawings
from fitsheet import *
from film60 import fig,F as FR
F=pickle.load(open(W_+'fit.pkl','rb'))
def key(v): return cv2.warpAffine(np.load(W_+'key_%d.npy'%v),F[3,v],(560,680),flags=cv2.INTER_AREA)
def placed(k,i): q,x,y=fig(k,i); return q,x,y
def reg(T,q,M,modes=(cv2.MOTION_AFFINE,),sig=(4,1.5)):
    "T premultiplied on the canvas, q premultiplied figure, M first guess"
    b=lambda a,s_:cv2.GaussianBlur(a,(0,0),s_); f=cv2.warpAffine(q,M,(560,680),flags=cv2.INTER_CUBIC); Q=np.eye(2,3,dtype=np.float32)
    for s_ in sig: cc,Q=cv2.findTransformECC(b(greyp(T),s_),b(greyp(f),s_),Q,cv2.MOTION_AFFINE,(3,300,1e-7),None,3)
    I=cv2.invertAffineTransform(Q); I[0,1]=I[1,0]=0; return cc,(np.vstack([I,[0,0,1]])@np.vstack([M,[0,0,1]]))[:2].astype(np.float32)
if __name__=='__main__':
    C={}
    for k,i,v in ((0,0,0),(0,123,1),(1,0,1),(1,123,2),(2,0,2),(2,123,3),(3,0,3),(3,123,4),(4,0,3),(4,123,4)):
        q,x,y=fig(k,i); T=key(v); a,b_=box_(T[...,3]),box_(q[...,3]); sx,sy=(a[2]-a[0])/(b_[2]-b_[0]),(a[3]-a[1])/(b_[3]-b_[1]); M=np.float32([[sx,0,a[0]-b_[0]*sx],[0,sy,a[1]-b_[1]*sy]]); cc,M=reg(T,q,M); G=M.copy(); G[0,2]-=x*M[0,0]; G[1,2]-=y*M[1,1]; C[k,i]=G; print(k,i,v,'%.4f'%cc,np.round(G,3).tolist())
    pickle.dump(C,open(W_+'calib.pkl','wb'))
