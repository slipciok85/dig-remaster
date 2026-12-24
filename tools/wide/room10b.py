# sides of the cleft in the asteroid: the rock turned round at the join, where every line meets itself, and bent more and more.
# taken from what is seen, because the charges open a hole beside the join. python room10b.py -> maps.pkl, picture in /tmp/a10.pkl
import sys,types; sys.path[:0]=['/home/claude/work/wide','/home/claude/work/depth']; sys.modules.setdefault("try2",types.ModuleType("try2"))
import numpy as np,pickle,struct
def rd(f): d=open(f,'rb').read(); w,h=struct.unpack('<2i',d[:8]); return w,h
w,h=rd('/home/claude/work/wide/dump/10_0.raw'); B=64
yy,xx=np.mgrid[0:h,0:B].astype(float); t=np.clip(xx/34,0,1); s=t*t*(3-2*t)
def side(a,sg):
    X=1+xx*(1-.30*s)+s*(7*np.sin(yy/21+a)+4*np.sin(yy/9.+2*a)); Y=yy+s*sg*(26+9*np.sin(yy/45+a))+s*3*np.sin(xx/7+a)
    X=np.abs(X-1)+1; Y=np.where(Y<0,-Y,Y); Y=np.where(Y>h-1,2*(h-1)-Y,Y); return np.rint(X).astype(np.int32).clip(1,w-1),np.rint(Y).astype(np.int32).clip(0,h-1)
Xl,Yl=side(.7,1); Xr,Yr=side(2.1,-1)
C=pickle.load(open('/home/claude/work/wide/maps.pkl','rb')); C[10]=(w,np.ascontiguousarray((Yl*1024+Xl)[:,::-1]).astype(np.int32),(Yr*1024+w-1-Xr).astype(np.int32)); pickle.dump(C,open('/home/claude/work/wide/maps_new10.pkl','wb'))
