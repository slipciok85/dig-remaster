"""near.py recdir number out.jpg x0 x1 y0 y1 [step [from [to]]] : one recorded scene, a piece of the place (game pixels), every so many pictures"""
import sys,glob,pickle,cv2,numpy as np
O,no,out=sys.argv[1],int(sys.argv[2]),sys.argv[3]; x0,x1,y0,y1=[float(v) for v in sys.argv[4:8]]; step=int(sys.argv[8]) if len(sys.argv)>8 else 6; a=int(sys.argv[9]) if len(sys.argv)>9 else 0; b=int(sys.argv[10]) if len(sys.argv)>10 else 9999
f=glob.glob(O+'/%03d_*.pkl'%no)[0]; q=pickle.load(open(f,'rb')); v=cv2.VideoCapture(f[:-4]+'.mp4'); T=[]
while True:
    ok,p=v.read()
    if not ok: break
    T.append(p)
H,W=T[0].shape[:2]; k=H/200.; X0,X1=[int(W/2+(x-q['cam'][0])*k) for x in (x0,x1)]; Y0,Y1=[int((y-q['cam'][1]+100)*k) for y in (y0,y1)]; X0,Y0=max(0,X0),max(0,Y0); L=[]
for i in range(a,min(b,len(T)),step): g=T[i][Y0:Y1,X0:X1].copy(); cv2.putText(g,'%.2f'%(i/30),(3,12),0,.4,(0,255,255),1); L.append(g)
n=max(1,min(12,1900//L[0].shape[1])); L+=[L[0]*0]*(-len(L)%n); s=np.vstack([np.hstack(L[i:i+n]) for i in range(0,len(L),n)]); cv2.imwrite(out,s,[1,88]); print(len(T),'cam',q['cam'],s.shape)
