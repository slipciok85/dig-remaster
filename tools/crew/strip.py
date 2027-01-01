"""strip.py out.jpg bin scene from to every [cols] : what is seen, on a ground with a line for every ten pixels of the game: whoever glides is seen against them"""
import sys; sys.path.insert(0,'/home/claude/work/crew')
import crew,numpy as np,cv2
out,b,name,a,z,ev=sys.argv[1],sys.argv[2],sys.argv[3],float(sys.argv[4]),float(sys.argv[5]),float(sys.argv[6]); cols=int(sys.argv[7]) if len(sys.argv)>7 else 12; C=crew.CELLS; R=[]
for nm in name.split(','):
    for n_,F in crew.scenes(b,{nm}):
        P=[]; t0=a
        for t,B in F:
            if t>=t0-1 and t<=z: P.append((t,B)); t0+=ev
        L=[g for _,B in P for g in B if g['z']]
        if not L: continue
        x0=min(int(g['left']) for g in L)-4; x1=max(int(g['left'])+g['w'] for g in L)+4; y0=min(int(g['top']) for g in L)-2; y1=max(int(g['top'])+g['h'] for g in L)+6; W,H=x1-x0,y1-y0; T=[]
        for t,B in P:
            f=np.full((H,W,3),(104,88,92),np.float32)
            for u in range(int(np.ceil(x0/C/10))*10,int(x1/C)+1,10): f[:,min(f.shape[1]-1,int(u*C)-x0)]=(130,112,116) if u%50 else (170,150,150)
            for v in range(int(np.ceil(y0/C/10))*10,int(y1/C)+1,10): f[min(f.shape[0]-1,int(v*C)-y0),:]=(118,102,106)
            for g in B:
                if not g['z']: continue
                q=crew.lay(g,x0,y0,W,H); al=q[...,3:]/255; f=f*(1-al)+q[...,2::-1]
            f=f.clip(0,255).astype(np.uint8).copy(); cv2.putText(f,'%.2f'%(t/1000),(2,9),0,.3,(255,255,255),1,cv2.LINE_AA); T.append(f)
        while len(T)%cols: T.append(np.zeros_like(T[0]))
        g=np.vstack([np.hstack(T[r:r+cols]) for r in range(0,len(T),cols)]); g=np.pad(g,((12,0),(0,0),(0,0))).copy(); cv2.putText(g,nm,(2,10),0,.36,(0,255,255),1,cv2.LINE_AA); R.append(g)
w=max(r.shape[1] for r in R); im=np.vstack([np.pad(r,((0,4),(0,w-r.shape[1]),(0,0))) for r in R]); print(im.shape); cv2.imwrite(out,im,[1,90])
