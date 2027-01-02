# what lies between two pictures (RIFE, MIT): mid(a,b,t) with a, b h x w x 3 rgb 0..255
import numpy as np,ncnn,cv2
M='/home/claude/work/models/rife/'
class Warp(ncnn.Layer):
    def __init__(s): super().__init__(); s.one_blob_only=False
    def forward(s,bottom,top,opt):
        im=np.array(bottom[0]); f=np.array(bottom[1]); c,h,w=im.shape; X,Y=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32)); mx,my=X+f[0],Y+f[1]
        o=np.stack([cv2.remap(im[i],mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) for i in range(c)]).astype(np.float32); o=np.ascontiguousarray(o); m=ncnn.Mat(o); top[0].clone_from(m,opt.blob_allocator); return 0
_keep=[]
def mk(): w=Warp(); _keep.append(w); return w
def rm(l): pass
net=ncnn.Net(); net.opt.use_vulkan_compute=False; net.opt.num_threads=2; net.opt.use_fp16_arithmetic=False; net.opt.use_fp16_storage=False; net.opt.use_fp16_packed=False; net.opt.use_packing_layout=False; net.register_custom_layer('rife.Warp',mk,rm); assert net.load_param(M+'flownet.param')==0; assert net.load_model(M+'flownet.bin')==0
def mid(a,b,t):
    if t<=.001: return a.astype(np.float32)
    if t>=.999: return b.astype(np.float32)
    h,w=a.shape[:2]; H,W=(h+31)//32*32,(w+31)//32*32; p=lambda q:np.ascontiguousarray(cv2.copyMakeBorder(q.astype(np.float32)/255,0,H-h,0,W-w,cv2.BORDER_REPLICATE).transpose(2,0,1))
    A,B,T=p(a),p(b),np.full((1,H,W),t,np.float32); ex=net.create_extractor(); ex.input('in0',ncnn.Mat(A).clone()); ex.input('in1',ncnn.Mat(B).clone()); ex.input('in2',ncnn.Mat(T).clone()); r,o=ex.extract('out0'); assert r==0; return (np.array(o).transpose(1,2,0)[:h,:w]*255).clip(0,255)
if __name__=='__main__':
    import time
    from film60 import F
    a,b=F[10][30:640,920:1230],F[11][30:640,920:1230]; t=time.time(); m=mid(a,b,.5); print('%.1f s'%(time.time()-t),m.shape,m.mean(),a.mean()); cv2.imwrite('/dev/shm/t/mid.png',np.hstack([a,m.astype(np.uint8),b])[...,::-1])
