"""where head, knees and feet are in a cut out frame. pose.track(P) -> n x 33 x 4 (x, y, depth, seen) in the pixels of the frame"""
import numpy as np,cv2
from ai_edge_litert.interpreter import Interpreter
_I=Interpreter('/home/claude/work/dl/mp/x/mediapipe/modules/pose_landmark/pose_landmark_full.tflite',num_threads=2); _I.allocate_tensors(); _in=_I.get_input_details()[0]; _out=_I.get_output_details()
def one(rgb,cx,cy,size):
    k=256/size; M=np.float32([[k,0,128-cx*k],[0,k,128-cy*k]]); a=cv2.warpAffine(rgb.astype(np.float32),M,(256,256),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR,borderValue=(150,160,170)); _I.set_tensor(_in['index'],(a[None]/255).astype(np.float32)); _I.invoke()
    o=[q for q in _out if q['shape'][-1]==195][0]; l=_I.get_tensor(o['index']).reshape(39,5)[:33]; r=np.empty((33,4)); r[:,0]=(l[:,0]-128)/k+cx; r[:,1]=(l[:,1]-128)/k+cy; r[:,2]=l[:,2]/k; r[:,3]=1/(1+np.exp(-l[:,3])); return r
def flat(p,bg=(150,160,170)): p=p.astype(np.float32); A=p[...,3:]/255; return p[...,:3]*A+np.float32(bg)*(1-A)
def track(P,flip=False,tries=((0,1.),(.02,1.06),(-.02,.95))):
    R=[]
    for p in P:
        f=flat(p); w=f.shape[1]; ys,xs=np.nonzero(p[...,3]>127); y0,y1=ys.min(),ys.max(); H=y1-y0+1; top=ys<y0+H*.5; cx=xs[top].mean(); cy=y0+H*.53; Q=[]
        for d,s in tries:
            Q.append(one(f,cx+d*H,cy,1.32*H*s))
            # and seen in a mirror, which brings left and right to the other side
            q=one(f[:,::-1],w-1-cx+d*H,cy,1.32*H*s); q[:,0]=w-1-q[:,0]; q[1:]=q[1:][[3,4,5,0,1,2,7,6,9,8,11,10,13,12,15,14,17,16,19,18,21,20,23,22,25,24,27,26,29,28,31,30]]; Q.append(q)
        R.append(np.median(Q,0))
    return np.stack(R)
