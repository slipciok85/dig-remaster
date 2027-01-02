# the turn in even steps: where the drawings come from two figures of the film, what lies between is drawn anew from both. new_<p>.npz -> /dev/shm/t/new_<p>.npz
from rife4 import *
import os,sys
W_='/home/claude/work/suitpack/'; W,H=560,680
from squash import squash
def onto(m,was):
    "his helmet stays where it was"
    g=lambda q:((q[...,:3]@np.float32((.3,.5,.2)))+110*(1-q[...,3]/255)).astype(np.float32)[50:190,170:400]; w=cv2.createHanningWindow((230,140),cv2.CV_32F); (dx,dy),c=cv2.phaseCorrelate(g(m),g(was),w); return cv2.warpAffine(m,np.float32([[1,0,dx],[0,1,dy]]),(W,H),flags=cv2.INTER_CUBIC).clip(0,255),(round(dx,1),round(dy,1),round(c,2))
if __name__=='__main__':
    for p in map(int,sys.argv[1:]):
        D=np.load('/dev/shm/t/new_%d.npz'%p)['D'].astype(np.float32); O=D.copy()
        for a,b in ((10,13),(17,20),(20,23)):
            for j in range(a+1,b): D[j],w=onto(mid4(O[a],O[b],(j-a)/(b-a))[0],O[j]); print(p,j,w,flush=True)
        D[40]=squash(D[40]); D[39]=squash(D[39]); np.savez_compressed('/dev/shm/t/new_%d.npz'%p,D=D.round().clip(0,255).astype(np.uint8)); A=D[...,3]>120; print(p,[int((A[i]^A[i+1]).sum()/100) for i in range(40)],flush=True)
    os._exit(0)
