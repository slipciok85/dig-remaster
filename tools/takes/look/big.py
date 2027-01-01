"big.py recdir no out.jpg from to step cols width [x0,x1,y0,y1 in parts of the region]: pictures of one scene, large"
import sys,glob,pickle,cv2,numpy as np
sys.path.insert(0,'/home/claude/work/anim'); import importlib.util as u; s=u.spec_from_file_location('p','/home/claude/work/anim/parts.py'); P=u.module_from_spec(s); s.loader.exec_module(P)
O,no,out,a,b,st,cols,w=sys.argv[1:9]; no,a,b,st,cols,w=int(no),int(a),int(b),int(st),int(cols),int(w)
g=sorted(glob.glob(O+'/%03d_*.pkl'%no))[0]; q=pickle.load(open(g,'rb')); v=cv2.VideoCapture(g[:-4]+'.mp4'); F=[]
while True:
    ok,p=v.read()
    if not ok: break
    F.append(p)
x,y,n,h=P.region(q,F[0].shape[1],F[0].shape[0])
c=[float(t) for t in sys.argv[9].split(',')] if len(sys.argv)>9 else [0,1,0,1]
X0,X1,Y0,Y1=int(x+c[0]*n),int(x+c[1]*n),int(y+c[2]*h),int(y+c[3]*h); hh=int(w*(Y1-Y0)/(X1-X0)); T=[]
for i in range(a,min(b,len(F)),st):
    t=cv2.resize(F[i][Y0:Y1,X0:X1],(w,hh),interpolation=cv2.INTER_AREA if X1-X0>w else cv2.INTER_CUBIC); cv2.putText(t,'%d'%i,(3,14),0,.45,(0,255,255),1); T.append(t)
while len(T)%cols: T.append(np.zeros((hh,w,3),np.uint8))
I=np.vstack([np.hstack(T[r:r+cols]) for r in range(0,len(T),cols)]); cv2.imwrite(out,I,[1,90]); print(I.shape,'pictures',len(F))
