"python3 figure.py lib.pkl out.png K cols film:first:last:step ... : whole drawings before and after"
import sys; A=sys.argv; sys.argv=sys.argv[:1]; sys.path.insert(0,'/home/claude/work/lips')
from strip import *
R=pickle.load(open(A[1],'rb')); T=Takes(); K=float(A[3]); L=[]
for z in A[5:]:
    i,a,b,st=[int(q) for q in z.split(':')]; t=T.T[i]
    for j in range(a,min(b,t['n']),st):
        c,al=T.draw(t,j,j+1); q=np.dstack([c[0].astype(np.float32)*al[0][...,None]/255.,al[0].astype(np.float32)]); r=q.copy(); d=R.get(i,{}).get(j)
        if d is not None: px=d['px'].astype(np.float32); X,Y=d['x']-t['x0'],d['y']-t['y0']; r[Y:Y+px.shape[0],X:X+px.shape[1]]=px
        V=[]
        for im in (q,r): im=on(im,(150,120,100)); y0,y1=0,int(im.shape[0]*.62); im=cv2.resize(im[y0:y1].clip(0,255).astype(np.uint8),None,fx=K,fy=K,interpolation=cv2.INTER_AREA); V.append(im)
        V=np.vstack(V); cv2.putText(V,'%d:%d'%(i,j),(3,13),0,.42,(255,255,255),1,cv2.LINE_AA); L.append(V)
h=max(q.shape[0] for q in L); w=max(q.shape[1] for q in L); L=[cv2.copyMakeBorder(q,0,h-q.shape[0],0,w-q.shape[1],cv2.BORDER_CONSTANT,value=(60,60,60)) for q in L]; I=sheet(L,int(A[4])); cv2.imwrite(A[2],I[...,::-1]); print(I.shape)
