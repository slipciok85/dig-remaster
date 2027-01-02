import sys; sys.path.insert(0,'/home/claude/dig-page/tools/takes/lips')
import numpy as np, cv2
from takes import *
DAT='/dev/shm/t/takes_23.dat'
s=Takes(DAT); BG=np.float32([96,98,110])
def place(c,a,t,W=560,H=680,ox=300,oy=620):
    o=np.zeros((H,W,4),np.float32); x=ox+t['x0']; y=oy+t['y0']; h,w=a.shape; o[y:y+h,x:x+w]=np.dstack([c.astype(np.float32),a]); return o
def flat(q,bg=BG): k=q[...,3:]/255; return (q[...,:3]*k+bg*(1-k)).clip(0,255).astype(np.uint8)[...,::-1]
