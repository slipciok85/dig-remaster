"""dgrid.py out.png clip 0,4,8 size [m] [zoom]: drawings of a film as they stand in the game at that size, with a grid of ten pixels of the game around the spot where he stands"""
import sys,numpy as np,cv2
o,c,I,size=sys.argv[1:5]; m='m' in sys.argv[5:]; Z=int(next((a for a in sys.argv[5:] if a.isdigit()),3)); size=float(size); z=np.load('/home/claude/work/drawn/out/act_%s.npz'%c); D,b=z['D'],[int(v) for v in z['box']]; T=[]; I=[int(i) for i in I.split(',')]
al=D[I][...,3].max(0)>8; ys,xs=np.nonzero(al); kx,ky=size/8/1.10,size/8/1.15
X0,X1=(b[0]+xs.min())*kx,(b[0]+xs.max()+1)*kx
if m: X0,X1=-X1,-X0
Y0,Y1=(b[1]+ys.min())*ky,(b[1]+ys.max()+1)*ky; x0,x1,y0,y1=int(X0)-6,int(X1)+6,int(Y0)-6,int(Y1)+6
for i in I:
    d=D[i][:,::-1] if m else D[i]; bx=-(b[0]+d.shape[1]) if m else b[0]; M=np.float32([[kx*Z,0,(bx*kx-x0)*Z],[0,ky*Z,(b[1]*ky-y0)*Z]]); q=cv2.warpAffine(d,M,((x1-x0)*Z,(y1-y0)*Z),flags=cv2.INTER_AREA).astype(np.float32); a=q[...,3:]/255; g=(np.full(q.shape[:2]+(3,),(90,60,92),np.float32)*(1-a)+q[...,:3]*(a if d[d[...,3]<250][...,:3].max(initial=0)>0 else 1)).clip(0,255).astype(np.uint8)[...,::-1].copy()
    for u in range(-(-x0//10)*10,x1,10): cv2.line(g,((u-x0)*Z,0),((u-x0)*Z,g.shape[0]),(150,130,130) if u else (255,255,120),1); cv2.putText(g,str(u),((u-x0)*Z+1,g.shape[0]-2),0,.3,(255,255,255),1)
    for u in range(-(-y0//10)*10,y1,10): cv2.line(g,(0,(u-y0)*Z),(g.shape[1],(u-y0)*Z),(150,130,130) if u else (255,255,120),1); cv2.putText(g,str(u),(1,(u-y0)*Z-1),0,.3,(255,255,255),1)
    g=np.pad(g,((13,3),(0,3),(0,0))).copy(); cv2.putText(g,'%s %d'%(c,i),(2,10),0,.36,(0,255,255),1); T.append(g)
n=max(1,1900//T[0].shape[1]); T+=[T[0]*0]*(-len(T)%n); im=np.vstack([np.hstack(T[j:j+n]) for j in range(0,len(T),n)]); cv2.imwrite(o,im); print(im.shape,b)
