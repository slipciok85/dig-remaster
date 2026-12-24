# the four painted surfaces as one picture, 1201 of icons.dat: only the finer half of what was painted, repeating without a seam
import cv2,numpy as np,os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
def surface(fn,wide,n=768):
    g=cv2.imread(fn,0).astype(np.float32); N=g.shape[0]; k=56 # the edges run into each other
    e=np.abs(g[:,0]-g[:,-1]).mean()/np.abs(g[:,1]-g[:,0]).mean(); w=np.linspace(0,1,k,dtype=np.float32); w=w*w*(3-2*w)
    if e>1.6: # not quite seamless: cross over
        a=g[:,:N-k].copy(); a[:,:k]=g[:,:k]*w+g[:,N-k:]*(1-w); b=a[:N-k].copy(); b[:k]=a[:k]*w[:,None]+a[N-k:]*(1-w[:,None]); g=b
    h=g.shape[0]; t=np.tile(g,(3,3)); lo=cv2.GaussianBlur(t,(0,0),wide); s=cv2.GaussianBlur((t-lo)**2,(0,0),wide*2.5)**.5; t=(t-lo)/(s+6); t=cv2.resize(t[h:2*h,h:2*h],(n,n),interpolation=cv2.INTER_AREA); print(fn,'edge',round(e,2),'spread',t.std())
    return np.clip(128+t/t.std()*30,8,248)
def picture():
    v=np.dstack([surface('rock.png',26),surface('ground.png',15),surface('metal.png',30),surface('grown.png',24)]); return (np.round(v/6)*6).astype(np.uint8)
if __name__=='__main__': v=picture(); cv2.imwrite('/tmp/sut/paint.png',np.hstack([v[...,i] for i in range(4)]))
