# every drawing with its number: python3 catalog.py -> /tmp/sut/cat_<who>.jpg
import sys; sys.argv=['x','/dev/null']
src=open('pack2.py').read(); i=src.index('# What no search finds'); exec(src[:i])
import numpy as np,cv2
for who,n in(('low',140),('mag',100),('brink',120)):
    T=[]
    for k in range(n):
        t=np.zeros((150,120,3),np.float32)+[112,72,100]
        try:
            q=sprite(who,k,False)[0].astype(np.float32); s=min(116/q.shape[1],132/q.shape[0],.5); q=cv2.resize(q,None,fx=s,fy=s,interpolation=cv2.INTER_AREA); y=148-q.shape[0]; x=(120-q.shape[1])//2; r=t[y:y+q.shape[0],x:x+q.shape[1]]; r[:]=q[...,:3]+r*(1-q[...,3:]/255)
        except Exception as e: pass
        t=t.clip(0,255).astype(np.uint8).copy(); cv2.putText(t,str(k),(2,12),0,.42,(255,255,0),1); T.append(t)
    while len(T)%20: T.append(T[0]*0)
    cv2.imwrite(f'/tmp/sut/cat_{who}.jpg',np.vstack([np.hstack(T[i:i+20]) for i in range(0,len(T),20)])[...,::-1])
