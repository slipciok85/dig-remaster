"""zoom.py recdir out.jpg number x0 x1 y0 y1 from to step cols high: a part of the room, picture by picture (30 a second)"""
import sys,glob,pickle,cv2,numpy as np
O,out,n=sys.argv[1],sys.argv[2],int(sys.argv[3]); X0,X1,Y0,Y1=[float(a) for a in sys.argv[4:8]]; a,b,st,cols,H=[int(q) for q in sys.argv[8:13]]
f=glob.glob(O+'/%03d_*.pkl'%n)[0]; q=pickle.load(open(f,'rb')); v=cv2.VideoCapture(f[:-4]+'.mp4'); T=[]
while True:
    ok,p=v.read()
    if not ok: break
    T.append(p)
h,w=T[0].shape[:2]; k=h/200.; kx=k/1.2; cx,cy=q["cam"]; x0,x1=int(w/2+(X0-cx)*kx),int(w/2+(X1-cx)*kx); y0,y1=int((Y0-cy+100)*k),int((Y1-cy+100)*k); C=[]
for i in range(a,min(b,len(T)),st):
    c=T[i][max(0,y0):y1,max(0,x0):x1]; e=H/c.shape[0]; c=cv2.resize(c,None,fx=e,fy=e,interpolation=cv2.INTER_AREA if e<1 else cv2.INTER_CUBIC); cv2.putText(c,'%.2f'%(i/30.),(3,13),0,.45,(0,255,255),1); C.append(np.pad(c,((0,2),(0,2),(0,0))))
while len(C)%cols: C.append(np.zeros_like(C[0]))
s=np.vstack([np.hstack(C[i:i+cols]) for i in range(0,len(C),cols)]); cv2.imwrite(out,s,[1,90]); print(len(T),'cam',q['cam'],s.shape)
