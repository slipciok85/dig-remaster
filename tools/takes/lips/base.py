import numpy as np,cv2
from takes import *
FW,FH=128,140
def face_of(T,t,i,K=1,px=None):
    "the face of drawing i in the frame of the standing one, K times as large, colours multiplied by cover"
    c,a=px if px is not None else [q[0] for q in T.draw(t,i,i+1)]; d=np.dstack([c.astype(np.float32)*(a[...,None]/255.),a.astype(np.float32)])
    m=t['face'][i].copy(); M=np.array([[m[0,0],m[0,1],m[0,2]+m[0,0]*t['x0']+m[0,1]*t['y0']],[m[1,0],m[1,1],m[1,2]+m[1,0]*t['x0']+m[1,1]*t['y0']]]); S=np.array([[K,0,(K-1)/2],[0,K,(K-1)/2]],float); M=S@np.vstack([M,[0,0,1]])
    return cv2.warpAffine(d,M.astype(np.float32),(FW*K,FH*K),flags=cv2.INTER_CUBIC).clip(0,255)
def on(f,bg=(150,120,100)): return (f[...,:3]+np.float32(bg)*(1-f[...,3:]/255)).clip(0,255).astype(np.uint8)
