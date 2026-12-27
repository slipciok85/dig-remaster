"only the chosen drawings between their two paintings: nets2.py list first count columns"
import cv2,numpy as np,sys,os,pickle,zlib
sys.path[:0]=['/home/claude/work/fig','/home/claude/work/py','/home/claude/work/gait']
from view import art,bg
from packnear import choose
L=[tuple(map(int,l.split()[:3])) for l in open(sys.argv[1])]; a,n,c=map(int,sys.argv[2:5]); own=dict((tuple(map(int,k.split(':')[0].split('_'))),k.split(':')[1]) for k in sys.argv[5:]); R=[]; s=.33
for k in L[a:a+n]:
    f='net/%d_%d_%d.pkl'%k
    if not os.path.exists(f): continue
    dx,dy,Q,b=pickle.load(open(f,'rb')); u=own.get(k,choose(b)).replace('-',''); A,B=art(k[0]),art(k[1]); B=B[:,::-1] if k[2] else B; it=[(A,0,0)]+[(np.frombuffer(zlib.decompress(Q[int(t)][0]),np.uint8).reshape(Q[int(t)][1]).astype(np.float32)[...,[2,1,0,3]],Q[int(t)][2],Q[int(t)][3]) for t in u]+[(B,dx,dy)]; x0=min(q[1] for q in it); y0=min(q[2] for q in it); w=max(q[1]+q[0].shape[1] for q in it)-x0; h=max(q[2]+q[0].shape[0] for q in it)-y0; row=[]
    for m,(q,x,y) in enumerate(it): o=np.zeros((h,w,4),np.float32); o[y-y0:y-y0+q.shape[0],x-x0:x-x0+q.shape[1]]=q; im=cv2.resize(bg(o)[...,::-1],None,fx=s,fy=s,interpolation=cv2.INTER_AREA).copy(); m or cv2.putText(im,'%d_%d_%d:%s'%(*k,u),(1,10),0,.34,(255,255,255),1); row.append(im)
    R.append(np.hstack(row))
W=sorted(r.shape[1] for r in R)[int(len(R)*.93)]; R=[r if r.shape[1]<=W else cv2.resize(r,None,fx=W/r.shape[1],fy=W/r.shape[1],interpolation=cv2.INTER_AREA) for r in R]; rows=[]
for z in range(0,len(R),c): g=R[z:z+c]; H=max(r.shape[0] for r in g); g=[np.pad(r,((0,H-r.shape[0]),(0,W+6-r.shape[1]),(0,0))) for r in g]; g+=[g[0]*0]*(c-len(g)); rows.append(np.hstack(g))
im=np.vstack(rows); cv2.imwrite('/tmp/z.jpg',im,[1,92]); print(im.shape,len(R))
