# head sheet with half the detail, enlarged by the network that draws the body
import numpy as np,cv2,ncnn,sys; from PIL import Image
D='/home/claude/src/scummvm/backends/graphics/opengl/'
H=np.array(Image.open(sys.argv[4]).convert('RGBA')).astype(np.float32); N=int(sys.argv[1]); K=int(sys.argv[2])
net=ncnn.Net(); net.load_param(sys.argv[3]); net.load_model(D+'remaster_model.bin')
net.opt.num_threads=1
def up(im):
    for t in range(40):
        x=np.ascontiguousarray(im.transpose(2,0,1).astype(np.float32)/255); m=ncnn.Mat(x).clone(); e=net.create_extractor(); e.input('data',m); _,r=e.extract('out'); o=np.array(r,copy=True).transpose(1,2,0)*255
        o=np.clip(np.nan_to_num(o),0,255); back=cv2.resize(o,(im.shape[1],im.shape[0]),interpolation=cv2.INTER_AREA)
        if np.abs(back-im).mean()<9 and np.abs(back-im).max()<150: return o
    print('bad',np.abs(back-im).mean()); return o
out=np.zeros((2048,2048,4),np.uint8); s=N/370 # head about 370 px of a 512 cell
n=round(512*s)
for r in range(4):
    for c in range(4):
        a=H[r*512:r*512+512,c*512:c*512+512].copy(); a[...,:3]*=a[...,3:]/255; b=cv2.resize(a,(n,n),interpolation=cv2.INTER_AREA); al=b[...,3:]/255; rgb=np.where(al>.02,b[...,:3]/np.maximum(al,.02),0)
        k=al[...,0]>.45; px=rgb[k].astype(np.float32); cv2.setRNGSeed(3); _,l,cen=cv2.kmeans(px,K,None,(3,40,.5),4,cv2.KMEANS_PP_CENTERS); q=np.full((n,n,3),[88,62,86],np.float32); q[k]=px if c==3 and r<3 else cen[l[:,0]]
        u=up(q); A=up(np.repeat(np.where(k,255,0)[...,None],3,2).astype(np.float32)).mean(2)
        u=cv2.resize(u,(512,512),interpolation=cv2.INTER_CUBIC); A=cv2.resize(A,(512,512),interpolation=cv2.INTER_LINEAR); A=np.clip((A-90)*1.6,0,255); out[r*512:r*512+512,c*512:c*512+512]=np.dstack([np.clip(u,0,255),A]).astype(np.uint8)
Image.fromarray(out).save(sys.argv[5])
