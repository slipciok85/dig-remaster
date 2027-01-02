# the five figures of the new sheet, cut out of the green: suitpack/new_<v>.npy, colours times cover, 0..255, as float
import numpy as np,cv2
W='/home/claude/work/suitpack/'
def cutgreen(q,bg):
    "q rgb float, flat green: how much is covered, and the colour that is left (premultiplied)"
    d=q-bg; g=q[...,1]-np.maximum(q[...,0],q[...,2]); G=bg[1]-max(bg[0],bg[2]); k=np.clip(g/G,0,1); k=np.clip((k-.04)/.92,0,1); a=1-k; p=q-bg*k[...,None]; p=np.clip(p,0,255*a[...,None]); return np.dstack([p,a*255]).astype(np.float32)
if __name__=='__main__':
    q=cv2.imread(W+'sheet1.png')[...,::-1].astype(np.float32); h,w=q.shape[:2]; bg=np.median(q[:60].reshape(-1,3),0); print('green',bg); c=cutgreen(q,bg); xs=(c[...,3]>128).any(0); runs=[]; a=None
    for x in range(w):
        if xs[x] and a is None: a=x
        if not xs[x] and a is not None:
            if x-a>60: runs.append((a,x))
            a=None
    print(runs); 
    for v,(a,b) in enumerate(runs): m=c[:,max(0,a-20):b+20]; np.save(W+'new_%d.npy'%v,m); ys=np.nonzero((m[...,3]>128).any(1))[0]; print(v,'x0',a-20,m.shape,'y',ys[0],ys[-1])
