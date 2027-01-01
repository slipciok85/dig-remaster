"""many.py recdir out.jpg "76,77,78" [step [high [width]]]: several recorded scenes under each other, picture by picture, each cut out around the people in it"""
import sys,glob,pickle,cv2,numpy as np
O,out=sys.argv[1:3]; N=[int(v) for v in sys.argv[3].split(',')]; step=int(sys.argv[4]) if len(sys.argv)>4 else 4; H=int(sys.argv[5]) if len(sys.argv)>5 else 150; WIDE=int(sys.argv[6]) if len(sys.argv)>6 else 2400; R=[]
for n in N:
    g=glob.glob(O+'/%03d_*.pkl'%n)
    if not g: print(n,'is not there'); continue
    q=pickle.load(open(g[0],'rb')); v=cv2.VideoCapture(g[0][:-4]+'.mp4'); T=[]
    while True:
        ok,p=v.read()
        if not ok: break
        T.append(p)
    h,w=T[0].shape[:2]; ky=h/200.; kx=ky/1.2; cx,cy=q['cam']; X=q['x']; Y=q['y']; a=np.abs(T[0].astype(int)-T[len(T)//2].astype(int)).max(2)
    x0,x1=int(w/2+(min(X)-46-cx)*kx),int(w/2+(max(X)+46-cx)*kx); y0,y1=int((min(Y)-80-cy+100)*ky),int((max(Y)+10-cy+100)*ky); x0,x1=max(0,x0),min(w,max(x1,x0+60)); y0,y1=max(0,y0),min(h,max(y1,y0+60)); C=[]; last=None
    for i in range(0,len(T),step):
        c=T[i][y0:y1,x0:x1]; e=H/c.shape[0]; c=cv2.resize(c,None,fx=e,fy=e,interpolation=cv2.INTER_AREA if e<1 else cv2.INTER_CUBIC)
        s=cv2.GaussianBlur(c,(0,0),2).astype(np.float32)
        if last is not None and i+step<len(T) and np.abs(s-last).max(2)[int(H*.1):].mean()<.9: continue # nothing new
        last=s; cv2.putText(c,'%.1f'%(i/30.),(2,11),0,.36,(0,255,255),1); C.append(np.pad(c,((0,1),(0,1),(0,0))))
    per=max(1,WIDE//C[0].shape[1]); lab=np.zeros((14,WIDE,3),np.uint8); cv2.putText(lab,g[0].split('/')[-1][:-4]+'  %.1f s'%(len(T)/30.),(3,11),0,.42,(255,255,255),1); R.append(lab)
    for i in range(0,len(C),per): r=np.hstack(C[i:i+per]); R.append(np.pad(r,((0,0),(0,WIDE-r.shape[1]),(0,0))))
s=np.vstack(R); cv2.imwrite(out,s,[1,86]); print(s.shape)
