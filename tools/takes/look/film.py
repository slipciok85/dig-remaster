"""film.py out.jpg clip[:from:to] ...: 14 drawings of each film (built drawings), with their numbers"""
import sys,numpy as np,cv2; D='/home/claude/work/drawn/out/act_%s.npz'; rows=[]
for a in sys.argv[2:]:
    c,*r=a.split(':'); z=np.load(D%c); X=z['D']; N=len(X); i0,i1=(int(r[0]),int(r[1])) if r else (0,N-1); I=np.unique(np.linspace(i0,min(i1,N-1),14).round().astype(int)); T=[]
    al=X[I][...,3].max(0)>8; ys,xs=np.nonzero(al); y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1
    for i in I:
        d=X[i][y0:y1,x0:x1].astype(np.float32); m=d[...,3:]/255; g=(d[...,:3]*(m if d[...,:3].max()>0 else m)+np.array([120,110,130],np.float32)*(1-m)).clip(0,255).astype(np.uint8); s=float(__import__("os").environ.get("H","230"))/g.shape[0]; g=cv2.resize(g,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)[...,::-1].copy(); cv2.putText(g,str(i),(2,14),0,.45,(255,255,255),1); T.append(g)
    row=np.hstack(T); row=np.vstack([np.zeros((18,row.shape[1],3),np.uint8),row]); cv2.putText(row,'%s (%d)'%(c,N),(2,13),0,.45,(0,255,255),1); rows.append(row)
W=min(1900,max(r.shape[1] for r in rows)); rows=[cv2.resize(r,None,fx=min(1,W/r.shape[1]),fy=min(1,W/r.shape[1]),interpolation=cv2.INTER_AREA) for r in rows]; im=np.vstack([np.pad(r,((0,4),(0,W-r.shape[1]),(0,0))) for r in rows]); cv2.imwrite(sys.argv[1],im,[1,88]); print(im.shape)
