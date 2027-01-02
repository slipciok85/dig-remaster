import numpy as np,cv2
W,H=560,680
def squash(q,top=49.,hold=132.):
    "the helmet from behind is a little too tall for its film"
    a=q[...,3]>40; y0=float(np.nonzero(a.any(1))[0][0])
    if y0>=top: return q
    k=(hold-top)/(hold-y0); Y=np.arange(H,dtype=np.float32); src=np.where(Y<hold,hold-(hold-Y)/k,Y).astype(np.float32); X=np.arange(W,dtype=np.float32); return cv2.remap(q,np.repeat(X[None],H,0),np.repeat(src[:,None],W,1),cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT).clip(0,255)
