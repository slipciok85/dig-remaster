"""ogrid.py out.png scene anim i,j,k... [zoom]: original pictures with a grid of ten pixels, labelled with coordinates from the anchor"""
import sys; av=sys.argv[1:]; sys.argv=['x']; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup','/home/claude/work/beasts']
import os; os.chdir('/home/claude/work/drawn')
import numpy as np,cv2,ridge,seq
from cos import palettes
R=ridge.pictures('match/rm_all'); REAL=seq.real(); s=int(av[1]); PAL=palettes(20)[-1].astype(np.uint8); Z=int(av[4]) if len(av)>4 else 4
for row,an,dr,S in REAL[s]:
    if str(an)!=av[2]: continue
    a=av[3]; I=[int(v) for v in a.split(',')] if ',' in a else list(range(int(a.split('-')[0]),int(a.split('-')[1])+1)) if '-' in a else [int(a)]
    X=[(i,R.get((s,S[i][0]))) for i in I if i<len(S)]; X=[(i,q) for i,q in X if q]; x0=min(q[0] for _,q in X)-4; y0=min(q[1] for _,q in X)-4; x1=max(q[0]+q[2].shape[1] for _,q in X)+4; y1=max(q[1]+q[2].shape[0] for _,q in X)+4; T=[]
    for i,(x,y,px,on) in X:
        g=np.zeros((y1-y0,x1-x0,3),np.uint8)+np.uint8((90,60,92)); v=g[y-y0:y-y0+px.shape[0],x-x0:x-x0+px.shape[1]]; v[on]=PAL[px][on]; g=cv2.resize(g,None,fx=Z,fy=Z,interpolation=cv2.INTER_NEAREST)[...,::-1].copy()
        for u in range(-(-x0//10)*10,x1,10): cv2.line(g,((u-x0)*Z,0),((u-x0)*Z,g.shape[0]),(150,130,130) if u%50 else (230,220,220),1); cv2.putText(g,str(u),((u-x0)*Z+1,g.shape[0]-2),0,.3,(255,255,255),1)
        for u in range(-(-y0//10)*10,y1,10): cv2.line(g,(0,(u-y0)*Z),(g.shape[1],(u-y0)*Z),(150,130,130) if u%50 else (230,220,220),1); cv2.putText(g,str(u),(1,(u-y0)*Z-1),0,.3,(255,255,255),1)
        g=np.pad(g,((13,3),(0,3),(0,0))).copy(); cv2.putText(g,'%d (*%d)'%(i,S[i][1]),(2,10),0,.38,(0,255,255),1); T.append(g)
    n=max(1,1900//T[0].shape[1]); T+=[T[0]*0]*(-len(T)%n); im=np.vstack([np.hstack(T[j:j+n]) for j in range(0,len(T),n)]); cv2.imwrite(av[0],im); print(im.shape,'corner',x0,y0); break
