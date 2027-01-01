"rhythm of a walk or a run: which drawings are different ones, how long a cycle is, when each foot comes down, and where a cycle closes best"
import sys; sys.path.insert(0,'/home/claude/work/drawn')
from gait import *; from steps import way
import cv2
def small(P,k=.25): return np.stack([cv2.resize(np.dstack([p[...,:3].astype(np.float32)*(p[...,3:]/255.),p[...,3].astype(np.float32)]),None,fx=k,fy=k,interpolation=cv2.INTER_AREA) for p in P])
def distinct(P):
    "first frame of every drawing"
    s=small(P); d=np.abs(np.diff(s,axis=0)).mean((1,2,3)); on=np.abs(s).mean()*.004; I=[0]
    for i in range(1,len(P)):
        if d[i-1]>on: I.append(i)
    return np.array(I),s
def contacts(t,sight,lo=.45):
    "moments when the feet are farthest apart, and which one is in front"
    w=way(t,sight); d=gf(w[:,0]-w[:,1],1.2); E=[]
    for i in range(4,len(d)-4):
        q=d[i-4:i+5]
        if abs(d[i])==np.abs(q).max() and abs(d[i])>lo*np.abs(d).max():
            a,b,c=np.abs(d[i-1:i+2]); x=i+(a-c)/(2*(a-2*b+c)) if a-2*b+c<-1e-6 else i; E.append((float(np.clip(x,i-1,i+1)),'L' if d[i]>0 else 'R',float(abs(d[i]))))
    # two in a row with the same foot: only the wider one
    o=[]
    for e in E:
        if o and o[-1][1]==e[1] and e[0]-o[-1][0]<16: o[-1]=max(o[-1],e,key=lambda q:q[2])
        else: o.append(e)
    return o
def period(t,lo,hi,a,b):
    "how many frames a cycle lasts, from all joints"
    x=t[a:b,[11,12,15,16,25,26,27,28],:2]; best=[]
    for T in range(lo,hi):
        n=len(x)-T
        if n<6: continue
        best.append((np.abs(x[T:]-x[:n]).mean(),T))
    e=np.array(best); k=int(e[:,0].argmin()); T=e[k,1]
    if 0<k<len(e)-1: p,q,r=e[k-1:k+2,0]; T+=(p-r)/(2*(p-2*q+r)) if p-2*q+r>1e-6 else 0
    return float(T),float(e[k,0])
if __name__=='__main__':
    W=[('low_side_a','low','side'),('low_walk4','low','front'),('low_walk4','low','slant'),('low_walk4','low','back'),('low_walk4','low','behind'),('side_walk_bm','brink','side'),('brink_walk4','brink','front'),('brink_walk4','brink','slant'),('brink_walk4','brink','back'),('brink_walk4','brink','behind'),('side_walk_bm','maggie','side'),('mag_walk4','maggie','front'),('mag_walk4','maggie','slant'),('mag_walk4','maggie','back'),('mag_walk4','maggie','behind')]
    R=[(f'run_{s}3',p,s) for p in ('low','brink','maggie') for s in ('front','slant','side','back','behind')]
    for f,p,s in (W if len(sys.argv)<2 else R):
        P,t,r,sx,sy=load(f,p,s); I,_=distinct(P); c=contacts(t,s); T=period(t,18,56,20,104 if len(sys.argv)<2 else len(t)); print('%-13s %-7s %-7s drawings %3d  cycle %.1f (off %.1f)'%(f,p,s,len(I),*T),' '.join('%s%.1f'%(e[1],e[0]) for e in c),' wide',[int(e[2]) for e in c])
