# in-between drawings with their cover: the way RIFE found is gone by colours and cover alike. mid4(a,b,t): premultiplied h x w x 4, 0..255
import numpy as np,cv2,rife
REC=[]
def forward(s,bottom,top,opt,old=rife.Warp.forward):
    im=np.array(bottom[0])
    if im.shape[0]==3: REC.append(np.array(bottom[1]).copy())
    return old(s,bottom,top,opt)
rife.Warp.forward=forward
BGR_=np.float32([96,98,110])
def go(q,f,h,w):
    q=cv2.copyMakeBorder(q,0,f.shape[1]-h,0,f.shape[2]-w,cv2.BORDER_REPLICATE); X,Y=np.meshgrid(np.arange(f.shape[2],dtype=np.float32),np.arange(f.shape[1],dtype=np.float32)); return cv2.remap(q,X+f[0],Y+f[1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)[:h,:w]
def mid4(a,b,t):
    h,w=a.shape[:2]; f=lambda q:q[...,:3]+BGR_*(1-q[...,3:]/255); REC.clear(); o=rife.mid(f(a),f(b),t); f0,f1=REC[-2],REC[-1]; w0,w1=go(a,f0,h,w),go(b,f1,h,w); c0,c1=f(w0),f(w1); d=c0-c1; n=(d*d).sum(2); m=((o-c1)*d).sum(2)/(n+12); m=np.where(n>60,m,1-t).clip(0,1).astype(np.float32); m=cv2.medianBlur((m*255).astype(np.uint8),3).astype(np.float32)[...,None]/255
    r=(w0*m+w1*(1-m)).clip(0,255); r[...,:3]=np.minimum(r[...,:3],r[...,3:]); return r,o
if __name__=='__main__':
    import time
    D=np.load('/dev/shm/t/put_3.npz')['D'].astype(np.float32); t=time.time(); L=[]
    for i in (3,12,30):
        r,o=mid4(D[i],D[i+1],1/3); L.append(np.hstack([f.clip(0,255)[40:420,110:480] for f in (D[i][...,:3]+BGR_*(1-D[i][...,3:]/255),o,r[...,:3]+BGR_*(1-r[...,3:]/255),np.repeat(r[...,3:],3,2))])); print([x.shape for x in REC][-3:],'%.1f'%(time.time()-t))
    cv2.imwrite('/dev/shm/t/mid4.jpg',np.vstack(L).astype(np.uint8)[...,::-1],[1,92])
