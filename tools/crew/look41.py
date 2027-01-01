"""look41.py recdir out.jpg number [step [cols [high]]]: one recorded scene picture by picture, cut out around the people in it"""
import sys,glob,pickle,cv2,numpy as np
O,out,n=sys.argv[1],sys.argv[2],int(sys.argv[3]); step=int(sys.argv[4]) if len(sys.argv)>4 else 3; cols=int(sys.argv[5]) if len(sys.argv)>5 else 10; H=int(sys.argv[6]) if len(sys.argv)>6 else 230
f=glob.glob(O+'/%03d_*.pkl'%n)[0]; q=pickle.load(open(f,'rb')); v=cv2.VideoCapture(f[:-4]+'.mp4'); T=[]
while True:
    ok,p=v.read()
    if not ok: break
    T.append(p)
h,w=T[0].shape[:2]; k=h/200.; kx=k/1.2; cx,cy=q['cam']; X=q['x']; Y=q['y']; pad=[int(a) for a in (sys.argv[7].split(',') if len(sys.argv)>7 else '48,48,92,14'.split(','))]
x0=int(w/2+(min(X)-pad[0]-cx)*kx); x1=int(w/2+(max(X)+pad[1]-cx)*kx); y0=int((min(Y)-pad[2]-cy+100)*k); y1=int((max(Y)+pad[3]-cy+100)*k); x0,x1=max(0,x0),min(w,x1); y0,y1=max(0,y0),min(h,y1); C=[]
for i in range(0,len(T),step):
    c=T[i][y0:y1,x0:x1]; e=H/c.shape[0]; c=cv2.resize(c,None,fx=e,fy=e,interpolation=cv2.INTER_AREA if e<1 else cv2.INTER_CUBIC); cv2.putText(c,'%.1f'%(i/30.),(3,12),0,.4,(0,255,255),1); C.append(c)
while len(C)%cols: C.append(np.zeros_like(C[0]))
s=np.vstack([np.hstack(C[i:i+cols]) for i in range(0,len(C),cols)]); cv2.imwrite(out,s,[1,88]); print(n,f.split('/')[-1],len(T),'pictures',s.shape,X[:2],Y[:2])
