"""Low's T-shirt has the same blue in all films: python3 shirt.py show|make [clip ...]
make: out/act_<clip>.npz anew, what it was stays beside it as .shirt.npz. Boots and shadows of the same blue go with it, black lines stay black"""
import sys,os,glob,shutil,numpy as np
from scipy.ndimage import gaussian_filter1d as gf
O='/home/claude/work/drawn/out/act_%s.npz'; IS=np.float32((19,21,52))
def shirt(d):
    a=d[...,3]>250; q=d[...,:3].astype(np.int16); b=a&(q[...,2]>q[...,0]+14)&(q[...,2]>=24)&(q[...,2]<74)&(q[...,0]<46)&(q[...,1]<46); ys=np.nonzero(a.any(1))[0]
    if not len(ys): return None
    m=b.copy(); y0,y1=ys[0],ys[-1]; w=np.nonzero(a.any(0))[0]; tall=(y1-y0)>.9*(w[-1]-w[0]); m[int(y0+(y1-y0)*(.60 if tall else .97)):]=False; p=q[m]
    if len(p)<600: return None
    k=(p//4); k=k[:,0]*4096+k[:,1]*64+k[:,2]; u,c=np.unique(k,return_counts=True); t=u[np.argmax(c)]; t=np.float32((t//4096,t//64%64,t%64))*4+2; near=np.abs(p-t).max(1)<7; return np.median(p[near],0)
def over(c,D):
    T=[shirt(d) for d in D[...]]; i=[k for k,t in enumerate(T) if t is not None]
    if len(i)<max(3,len(D)//5): return None
    v=np.stack([T[k] for k in i]); v=np.stack([np.interp(np.arange(len(D)),i,v[:,k]) for k in range(3)],1); return gf(v,2.5,axis=0,mode='nearest') if len(D)>8 else v
def turn(d,was):
    a=d[...,:3].astype(np.float32); add=IS-was; r,g,b=a[...,0],a[...,1],a[...,2]; w=np.clip((b-np.maximum(r,g)-3)/9.,0,1)*np.clip((b-9)/14.,0,1)*np.clip((92-b)/22.,0,1)*np.clip((66-r)/16.,0,1); o=d.copy(); o[...,:3]=np.clip(np.round(a+add*w[...,None]),0,255); return o
if __name__=='__main__':
    L=sys.argv[2:] or sorted(os.path.basename(f)[4:-4] for f in glob.glob(O%'low_*') if f.count('.')==2 and not f.endswith(('.tone.npz','.shirt.npz')))
    for c in L:
        f=O%c; keep=f[:-4]+'.shirt.npz'; z=dict(np.load(keep if os.path.exists(keep) and sys.argv[1]=='make' else f)); D=z['D']
        if sys.argv[1]=='show':
            v=over(c,D[::max(1,len(D)//10)])
            if v is None: print(c,'-'); continue
            e=np.abs(v-IS).max(1); print('%-16s %s worst %.0f'%(c,np.round(v[::3]).astype(int).tolist(),e.max()),'<<<' if e.max()>6 else '',flush=True); continue
        v=over(c,D)
        if v is None: print(c,'nothing'); continue
        if not os.path.exists(keep): shutil.copyfile(f,keep)
        z['D']=np.stack([turn(d,v[i]) for i,d in enumerate(D)]); np.savez_compressed(f,**z); u=over(c,z['D']); print(c,len(D),'was off by %.0f, now %.0f'%(np.abs(v-IS).max(),np.abs(u-IS).max()),flush=True)
