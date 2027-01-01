"""the things of the bag, painted, three times as large: python3 things.py -> t/things.npz (n x 672 x 720 x 4, straight), ids"""
import sys,os,time; sys.path[:0]=['/home/claude/work/ideas','/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2,ncnn,kit
IDS=[628,629,630,631,632,633,634,635,636,637,639,640,641,642,643,647,648,649,651,652,657,658,659,660,662,663,664,666,667,672,678,680,682,683,684,685,686,691,851,864,892]
net=ncnn.Net(); net.opt.num_threads=int(os.environ.get('T','1')); net.opt.use_vulkan_compute=False;  net.opt.lightmode=True; M='/tmp/rm/models/realesrgan-x4plus-anime'
net.load_param(M+'.param'); net.load_model(M+'.bin')
def up(rgb):
    "h x w x 3, 0..1 -> four times as large"
    H,W=rgb.shape[:2]; p=np.pad(rgb,((12,140),(12,140),(0,0)),mode='edge').astype(np.float32); O=np.zeros((H*4,W*4,3),np.float32)
    for y in range(0,H,104):
        for x in range(0,W,104):
            t=p[y:y+128,x:x+128]; plain=cv2.resize(t,(512,512),interpolation=cv2.INTER_CUBIC)[48:-48,48:-48]; h,w=min(416,H*4-y*4),min(416,W*4-x*4)
            if t.max()-t.min()<.004: O[y*4:y*4+h,x*4:x*4+w]=plain[:h,:w]; continue
            for go in range(4): # now and then the network runs away and a piece comes out black: with a little less contrast it does not
                k=(1,.96,.92,.86)[go]; q=((one((t-.5)*k+.5+(np.random.default_rng(go).normal(0,.003,t.shape).astype(np.float32) if go else 0))-.5)/k+.5)[48:-48,48:-48]; e=max(float(q.max())-1,-float(q.min()))
                if e<1 and np.isfinite(e): break
                print('   again',x,y,'%.2f'%e,flush=True)
            else: raise SystemExit('no good')
            O[y*4:y*4+h,x*4:x*4+w]=q[:h,:w]
    return O
def one(p):
    ex=net.create_extractor(); ex.input(net.input_names()[0],ncnn.Mat(np.ascontiguousarray(p.transpose(2,0,1))).clone()); r,o=ex.extract(net.output_names()[0]); q=np.array(o).transpose(1,2,0); return q
if __name__=='__main__':
    I=kit.icons(want=set(IDS)); O=[]
    for i in IDS:
        t=time.time(); q=I[i].astype(np.float32)/255; a=q[...,3]; c=np.where(a[...,None]>.02,q[...,:3]/np.maximum(a[...,None],.02),0)
        # the colours go on beyond the edge
        from scipy import ndimage as nd
        ix=nd.distance_transform_edt(a<.6,return_distances=False,return_indices=True); c=c[ix[0],ix[1]].clip(0,1); C=up(c).clip(0,1); al=up(np.repeat(a[...,None],3,2)).mean(2).clip(0,1); C=cv2.resize(C,(720,672),interpolation=cv2.INTER_AREA); al=cv2.resize(al,(720,672),interpolation=cv2.INTER_AREA); al=np.clip((al-.06)/.88,0,1); O.append(np.dstack([C,al])); print(i,C.shape,'%.0f s'%(time.time()-t),flush=True)
    np.savez_compressed('/home/claude/work/drawn/t/things.npz',D=(np.stack(O)*255+.5).astype(np.uint8),ids=np.array(IDS))
