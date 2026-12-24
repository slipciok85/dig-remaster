# the asteroid from outside: its side had the right shapes, but no rock on them. The grain of the room, turned round and bent, goes on there.
import sys,types; sys.path[:0]=['/home/claude/work/wide','/home/claude/work/depth']; sys.modules.setdefault("try2",types.ModuleType("try2"))
import numpy as np,pickle,cv2,paint as p
D=p.rooms(); pal,ix=D[9]; C=pickle.load(open('/home/claude/work/wide/maps.pkl','rb')); w,l,r=C[9]; h=ix.shape[0]; B=64
yy,xx=np.mgrid[0:h,0:B].astype(np.float32); s=np.clip(xx/20,0,1)
def do(c,f,seed):
    im=pal[f].astype(np.float32); now=pal[c].astype(np.float32)
    if seed: # the second dark spot was only a shadow of the first
        g=now.mean(-1); m=np.zeros((h,B),np.uint8); m[:110]=((cv2.GaussianBlur(g,(0,0),14)-g)[:110]>7)&(xx[:110]>4); m=cv2.dilate(m,np.ones((7,7),np.uint8)); now=cv2.inpaint(now.clip(0,255).astype(np.uint8),m,7,cv2.INPAINT_TELEA).astype(np.float32)
    e=im[:,::-1]; hi=e-cv2.GaussianBlur(e,(0,0),5); X=xx*(1-.2*s)+s*5*np.sin(yy/17+seed)+2; Y=yy+s*(16+8*np.sin(yy/33+seed))
    d=cv2.remap(hi,X,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    y=(now+d.clip(-45,45)*.95).clip(0,255); return p.local(pal,f,y,easy=1.5)
R=do(r,ix,1); L=do(l[:,::-1],ix[:,::-1].copy(),0)[:,::-1]
v=lambda a,b: p.picture(pal,ix,a,b)
cv2.imwrite('/tmp/a.png',cv2.resize(np.vstack([v(l,r),v(L,R)]).clip(0,255).astype(np.uint8),None,fx=2,fy=2,interpolation=2)[...,::-1])
C[9]=(w,l,R.astype(np.int32)); pickle.dump(C,open('/home/claude/work/wide/maps_new9.pkl','wb'))
