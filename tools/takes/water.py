"""the swimmer as he looks under water, blue and turquoise in the light that comes down to him: act_low_side27.0, act_low_slant27.0 -> .1
python3 water.py"""
import numpy as np
D_='/home/claude/work/drawn/out/act_low_'
FROM=np.float64([(232,160,120),(200,80,0),(18,20,62),(8,8,10)]); TO=np.float64([(84,206,204),(120,66,58),(20,42,122),(6,14,58)]) # skin, trousers, shirt, ink
M=np.linalg.solve(np.hstack([FROM,np.ones((4,1))]),TO)
def main():
    for s in ('side27','slant27'):
        z=np.load(D_+s+'.0.npz'); D=z['D'].copy(); q=D[...,:3].astype(np.float32); n,h,w=D.shape[:3]
        v=q@M[:3].astype(np.float32)+M[3].astype(np.float32); al=D[...,3]>0
        for i in range(n): # lighter where he faces the surface
            y=np.nonzero(al[i].any(1))[0]; t=np.clip((np.arange(h)-y.min())/max(1,np.ptp(y)),0,1)[:,None,None]; v[i]*=1.14-.26*t
        D[...,:3]=np.where(al[...,None],np.clip(v,0,255),0).round().astype(np.uint8); np.savez_compressed(D_+s+'.1.npz',D=D,**{k:z[k] for k in z.files if k!='D'}); print(s,n)
if __name__=='__main__': main()
