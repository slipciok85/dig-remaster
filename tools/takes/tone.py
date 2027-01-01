"""trousers, skin and Brink's jacket have the same plain colour in all films: python3 tone.py show|make clip ...
A film that ends with a picture out of another film drifts to the colours of that one, and some were lighter from the beginning. make: out/act_<clip>.npz anew, what it was stays beside it as .tone.npz"""
import sys,os,shutil,numpy as np,cv2
from scipy.ndimage import gaussian_filter1d as gf
O='/home/claude/work/drawn/out/act_%s.npz'
IS={'low':((192,74,0),(227,136,105)),'brink':((194,73,0),(237,140,98),(139,139.5,154.5)),'mag':((188,71,5),(225,135,101))}
def mode(p,least=150):
    if len(p)<least: return None
    q=(p//6).astype(int); k=q[:,0]*1849+q[:,1]*43+q[:,2]; u,c=np.unique(k,return_counts=True); m=u[np.argmax(c)]; near=np.abs(p-np.float32((m//1849,m//43%43,m%43))*6-3).max(1)<10; return np.median(p[near],0)
def tones(d):
    p=d[::2,::2].reshape(-1,4); p=p[p[:,3]>250][:,:3].astype(np.float32); r,g,b=p.T
    return [mode(p[(r-b>95)&(b<52)&(r>130)]),mode(p[(r>175)&(b>58)&(r-b>45)&(g<r*.8)&(b<r*.68)]),mode(p[(np.abs(r-g)<16)&(b>=r-4)&(b<r+44)&(r>95)&(r<200)],400)]
def gains(c,D):
    "for each drawing: by how much trousers and skin have to be multiplied"
    want=np.float32(IS[c.split('_')[0]]); T=[tones(d) for d in D]; R=[]
    for m in range(len(want)):
        i=[k for k,t in enumerate(T) if t[m] is not None]
        if len(i)<3: R.append(np.ones((len(D),3),np.float32)); continue
        v=np.stack([T[k][m] for k in i]); v=np.stack([np.interp(np.arange(len(D)),i,v[:,k]) for k in range(3)],1); v=np.stack([cv2.medianBlur(np.pad(v[:,k],2,mode='edge').astype(np.float32)[None],5)[0,2:-2] for k in range(3)],1); v=gf(v,2,axis=0,mode='nearest'); g=want[m]/np.maximum(v,1); g[:,want[m]<20]=1; R.append(np.clip(g,.72,1.35).astype(np.float32))
    return np.stack(R,1) # drawings x materials x rgb
def turn(d,g,who):
    a=d[...,:3].astype(np.float32); s=a.sum(-1)+1; q=np.dstack([a[...,0]/s,a[...,1]/s]); W=[]
    for m in range(len(g)):
        t=np.float32(IS[who][m])/g[m]; t=t[:2]/t.sum(); W.append(np.exp(-((q-t)**2).sum(-1)/(2*.05**2)))
    W=np.stack(W,-1); W=W/np.maximum(1,W.sum(-1,keepdims=True)); W*=np.clip((a.max(-1)-40)/40,0,1)[...,None]; k=1+((g[None,None]-1)*W[...,None]).sum(2); o=d.copy(); o[...,:3]=np.clip(np.round(a*k),0,255); return o
if __name__=='__main__':
    for c in sys.argv[2:]:
        f=O%c; keep=f[:-4]+'.tone.npz'; z=dict(np.load(keep if os.path.exists(keep) else f)); D=z['D']; g=gains(c,D); print(c,len(D),'trousers',np.round(g[::max(1,len(D)//8),0,:2],2).tolist(),'skin',np.round(g[::max(1,len(D)//8),1],2).tolist(),flush=True)
        if sys.argv[1]!='make': continue
        if not os.path.exists(keep): shutil.copyfile(f,keep)
        z['D']=np.stack([turn(d,g[i],c.split('_')[0]) for i,d in enumerate(D)]); np.savez_compressed(f,**z); h=gains(c,z['D']); print('   now',np.round(np.abs(h[:,0,:2]-1).max(),2),np.round(np.abs(h[:,1]-1).max(),2),flush=True)
