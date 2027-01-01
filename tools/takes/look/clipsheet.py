"clipsheet.py person clip out.jpg first last step cols width [x0,x1,y0,y1]: the drawings of a clip as they go into the game"
import sys,os; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']; os.chdir('/home/claude/work/drawn')
import numpy as np,cv2
p,c,out,a,b,st,cols,w=sys.argv[1:9]; a,b,st,cols,w=map(int,(a,b,st,cols,w)); z=np.load('out/act_%s_%s.npz'%(p,c)); D=z['D']; print(D.shape,z['box'])
q=[float(t) for t in sys.argv[9].split(',')] if len(sys.argv)>9 else [0,1,0,1]; H,W=D.shape[1:3]; X0,X1,Y0,Y1=int(q[0]*W),int(q[1]*W),int(q[2]*H),int(q[3]*H); T=[]
for i in range(a,min(b+1,len(D)),st):
    f=D[i][Y0:Y1,X0:X1].astype(np.float32); al=f[...,3:]/255; g=f[...,:3]*al+np.float32((120,150,200))*(1-al); g=cv2.resize(g,(w,int(w*(Y1-Y0)/(X1-X0))),interpolation=cv2.INTER_AREA).astype(np.uint8).copy(); cv2.putText(g,str(i),(3,14),0,.45,(0,0,255),1); T.append(g)
while len(T)%cols: T.append(np.zeros_like(T[0]))
I=np.vstack([np.hstack(T[r:r+cols]) for r in range(0,len(T),cols)]); cv2.imwrite(out,I,[1,90]); print(I.shape)
