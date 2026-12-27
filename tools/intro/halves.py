"in-between pictures from the finished ones: halves.py OUT DIR/piece.mp4 ...  (the pieces follow each other)"
import sys,cv2,numpy as np,ncnn
from render import writer,done,W,H
w,h=768,576; Y,X=np.mgrid[0:H,0:W].astype(np.float32)
Yq,Xq=np.mgrid[0:2000,0:2000].astype(np.float32)
class Warp(ncnn.Layer):
    def __init__(s): ncnn.Layer.__init__(s); s.one_blob_only=False; s.support_inplace=False; s.support_packing=False
    def forward(s,b,t,o):
        im,f=np.array(b[0]),np.array(b[1]); hh,ww=f.shape[1:]; x,y=Xq[:hh,:ww]+f[0],Yq[:hh,:ww]+f[1]; t[0].create(ww,hh,im.shape[0],allocator=o.blob_allocator); T=np.array(t[0],copy=False)
        for c in range(im.shape[0]): T[c]=cv2.remap(np.ascontiguousarray(im[c]),x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        return 0
N=ncnn.Net(); N.opt.num_threads=2; N.opt.use_vulkan_compute=False; N.opt.use_packing_layout=False; N.opt.use_fp16_storage=False; N.opt.use_fp16_arithmetic=False; N.opt.use_fp16_packed=False; N.opt.use_bf16_storage=False; keep=[]
def mk(): l=Warp(); keep.append(l); return l
N.register_custom_layer("rife.Warp",mk,lambda l:None); assert N.load_param('../models/rife/flownet.param')==0 and N.load_model('../models/rife/flownet.bin')==0
SIZES=((384,288),(512,384),(768,576)); P=64; DARK=1 # bright things on the black sky: what only one neighbour shows is dropped
def way1(a,b,w,h):
    def f(q):
        q=cv2.copyMakeBorder(cv2.cvtColor(cv2.resize(q,(w,h),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB),P,P,P,P,cv2.BORDER_REPLICATE).astype(np.float32).transpose(2,0,1)/255; return put(q)
    def put(q):
        z=ncnn.Mat(q.shape[2],q.shape[1],q.shape[0]); np.array(z,copy=False)[:]=q; return z
    I=[f(a),f(b),put(np.full((1,h+2*P,w+2*P),.5,np.float32))]; e=N.create_extractor()
    for k_,z in enumerate(I): e.input(f"in{k_}",z)
    r,F=e.extract("327"); r2,M=e.extract("332"); F=np.array(F)[:,P:P+h,P:P+w].copy(); M=np.array(M)[0,P:P+h,P:P+w].copy()
    assert np.abs(F).max()<max(w,h),'broken memory'
    return [cv2.resize(F[c],(W,H),interpolation=cv2.INTER_CUBIC)*(W/w if c%2==0 else H/h) for c in range(4)],np.clip(cv2.resize(M,(W,H)),0,1)[...,None]
def half(a,b):
    best=None
    for w,h in SIZES:
        fl,m=way1(a,b,w,h); A=cv2.remap(a,X+fl[0],Y+fl[1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(np.float32); B=cv2.remap(b,X+fl[2],Y+fl[3],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(np.float32); d=cv2.GaussianBlur(np.abs(A-B).mean(2),(0,0),12)
        out=A*m+B*(1-m); q=np.abs(A-B).max(2); z=np.clip((cv2.GaussianBlur(q,(0,0),1.2)-6)/10,0,1)[...,None]*DARK; out=out*(1-z)+np.minimum(A,B)*z; r=int(np.quantile(np.abs(np.array(fl)),.995))+6; v=1 if best is None else 0
        best=[(d,out,r)] if best is None else best+[(d,out,r)]
    D=np.array([q[0] for q in best]); t=D.mean((1,2)); k=int(t.argmin()); w_=1/(D+1.5)**4*np.where(np.arange(len(D))==k,3,1)[:,None,None]; w_/=w_.sum(0); 
    o=best[k][1]; r=min(best[k][2],90); K=np.ones((2*(r//8)+3,)*2,np.uint8); s_=lambda q,f:f(cv2.resize(cv2.GaussianBlur(q,(0,0),2),(W//8,H//8),interpolation=cv2.INTER_AREA),K)
    hi=np.maximum(s_(a,cv2.dilate),s_(b,cv2.dilate)); lo=np.minimum(s_(a,cv2.erode),s_(b,cv2.erode)); hi=cv2.GaussianBlur(cv2.resize(hi,(W,H)),(0,0),4).astype(np.float32)+14; lo=cv2.GaussianBlur(cv2.resize(lo,(W,H)),(0,0),4).astype(np.float32)-14
    return np.clip(np.clip(o,lo,hi),0,255).astype(np.uint8),k,t
def whole(fs):
    for f in fs:
        v=cv2.VideoCapture(f); n=0
        while 1:
            o,p=v.read()
            if not o: break
            if n%2==0: yield p
            n+=1
if __name__=='__main__':
    out,fs=sys.argv[1],sys.argv[2:]; DARK=0 if out[-1]=='-' else 1; out=out.rstrip('-'); p=writer(out)
    last=None; k=0
    for q in whole(fs):
        if last is not None:
            o,kk,t=half(last,q); p.stdin.write(o.tobytes())
        p.stdin.write(q.tobytes()); last=q; k+=1
    p.stdin.write(last.tobytes()); done(p,out); print(out,k)
