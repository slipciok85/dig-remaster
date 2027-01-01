"""fit.py clipA numA mA clipB numB[,numB..] mB: where the ground point of B lies against that of A, so that both drawings cover each other best (game pixels), and how well"""
import sys; av=sys.argv[1:]; sys.argv=['x']; sys.path[:0]=['/home/claude/work/drawn']
import numpy as np,cv2
O='/home/claude/work/drawn/out/act_%s.npz'; FX,FY=1.10,1.15; W,H=1400,1300; X0,Y0=700,900
def pic(c,n,m):
    z=np.load(O%c); d=z['D'][n]; b=z['box']; o=np.zeros((H,W,4),np.uint8); x,y=X0+int(b[0]),Y0+int(b[1]); o[y:y+d.shape[0],x:x+d.shape[1]]=d; o=o[:,::-1] if m else o; return o # mirrored about X0 = W/2
g=lambda q:cv2.GaussianBlur((q[...,:3]@np.float32((.3,.5,.2)))*(q[...,3]/255.)+(255-q[...,3])*.6,(0,0),2).astype(np.float32)/255
A=g(pic(av[0],int(av[1]),av[2]=='m')); a=cv2.resize(A,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
for n in av[4].split(','):
    B=g(pic(av[3],int(n),av[5]=='m')); b=cv2.resize(B,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA); (dx,dy),sure=cv2.phaseCorrelate(np.float64(1-b),np.float64(1-a)); best=None
    for u0,v0 in ((dx,dy),(0,0)):
        Q=np.float32([[1,0,-u0],[0,1,-v0]])
        try: cc,Q=cv2.findTransformECC(a,b,Q,cv2.MOTION_TRANSLATION,(3,300,1e-7),None,5)
        except cv2.error: continue
        if best is None or cc>best[0]: best=(cc,-Q[0,2]*2,-Q[1,2]*2)
    print('%s#%s%s -> %s#%s%s'%(av[0],av[1],av[2],av[3],n,av[5]),'offset %.2f %.2f'%(best[1]/FX/8,best[2]/FY/8),'fits %.3f'%best[0])
