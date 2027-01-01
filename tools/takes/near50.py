"near50.py recdir out.jpg no:frame[:n] ... : the pictures around one of a scene, and how far each is from the one before"
import sys,glob,pickle,cv2,numpy as np
sys.path.insert(0,'/home/claude/work/anim'); from scan import frames,box
O=sys.argv[1]; R=[]
for a in sys.argv[3:]:
    q=a.split(':'); f=glob.glob('%s/%03d_*.pkl'%(O,int(q[0])))[0]; d=pickle.load(open(f,'rb')); F=frames(f[:-4]+'.mp4'); H,W=F[0].shape[:2]; x0,y0,x1,y1=box(d,W,H); k=int(q[1]); n=int(q[2]) if len(q)>2 else 8; s=min(1.5,300/(y1-y0),1880/n/(x1-x0)); T=[]
    for i in range(k-n//2,k-n//2+n):
        i=min(max(i,0),len(F)-1); t=cv2.resize(F[i][y0:y1,x0:x1],None,fx=s,fy=s,interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_CUBIC); cv2.putText(t,'%d'%i,(3,13),0,.45,(0,255,255) if i!=k else (80,80,255),1); T.append(cv2.copyMakeBorder(t,0,4,0,3,cv2.BORDER_CONSTANT))
    r=np.hstack(T); cv2.putText(r,'%s: %d_%d'%(q[0],d['c'],d['a']),(3,r.shape[0]-9),0,.5,(255,255,255),1); R.append(r)
w=max(r.shape[1] for r in R); I=np.vstack([cv2.copyMakeBorder(r,0,0,0,w-r.shape[1],cv2.BORDER_CONSTANT) for r in R]); cv2.imwrite(sys.argv[2],I,[1,90]); print(I.shape)
