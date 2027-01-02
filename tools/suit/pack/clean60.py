# the drawings of the film with clean lines (Real-ESRGAN for drawn films, BSD) and in the colours of our own: cleaned(k,f) -> premultiplied canvas
import numpy as np,ncnn,cv2,os,time
M='/dev/shm/esr/realesr-animevideov3-x2'; net=ncnn.Net(); net.opt.use_vulkan_compute=False; net.opt.num_threads=2; assert net.load_param(M+'.param')==0 and net.load_model(M+'.bin')==0; _k=[]
def twice(rgb):
    h,w=rgb.shape[:2]; a=np.ascontiguousarray((rgb.astype(np.float32)/255).transpose(2,0,1)); m=ncnn.Mat(a).clone(); _k.append(m); ex=net.create_extractor(); ex.input('data',m); r,o=ex.extract('output'); q=np.array(o).transpose(1,2,0).clip(0,1)*255; _k.clear(); return q
if __name__=='__main__':
    import sys; sys.argv=['x']
    from paths import at
    BG=np.float32([96,98,110]); a=at(3,1); f=(a[...,:3]+BG*(1-a[...,3:]/255)).clip(0,255); t=time.time(); q=twice(f); print(q.shape,'%.1f s'%(time.time()-t)); s=cv2.resize(q,(560,680),interpolation=cv2.INTER_AREA); c=(slice(60,260),slice(285,470)); cv2.imwrite('/dev/shm/t/cl.png',cv2.resize(np.hstack([f[c],s[c]]).clip(0,255).astype(np.uint8)[...,::-1],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
