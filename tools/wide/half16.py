import os; os.chdir('/home/claude/work/wide')
import sys,pickle,cv2,numpy as np,struct,paint as p
C=pickle.load(open('maps.pkl','rb')); O=[]
for k,f in((16,'dump/16_0.raw'),(1028,'/tmp/dump/28_0.raw')):
    d=open(f,'rb').read(); w,h=struct.unpack('<2i',d[:8]); a=np.frombuffer(d[784:],np.uint8).reshape(h,w); pal=p.Pal(np.frombuffer(d[16:784],np.uint8).reshape(256,3),a); ix=(np.arange(h)[:,None]*1024+np.arange(w)[None]).astype(np.int32)
    fold=lambda n: (lambda x: np.where((x//n)%2==0,x%n,n-1-x%n))(np.arange(64))
    def side(f):
        if k==1028: # dark cloth behind the hands
            c=f[:,w-3-fold(14)]; rng=np.random.default_rng(3); 
            for x in range(14,64): c[:,x]=np.roll(c[:,x],int(5*np.sin((x-14)/12.)+(x-14)*.25)); 
            return (-1-a[c>>10,c&1023].astype(np.int32))
        return p.half(pal,f,guess=pal[f[:,w-2-fold(64)]])
    l=side(ix[:,::-1].copy()); r=side(ix); C[k]=(w,np.ascontiguousarray(np.asarray(l)[:,::-1]),np.asarray(r)); O.append(p.picture(pal,ix,C[k][1],C[k][2])[:200]); print(k,[x.shape for x in C[k][1:]],p.seam(pal,ix,C[k][2]),flush=True)
pickle.dump(C,open('/tmp/maps_new.pkl','wb')); cv2.imwrite('/tmp/a.png',cv2.resize(np.vstack(O),None,fx=3,fy=3,interpolation=0)[...,::-1])
