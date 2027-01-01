"the shovel that Low sticks into the sand before the ramp (object 130) as he holds it in the films: one new thing in the painting of place 15"
import sys; sys.path.insert(0,'/home/claude/work/plates')
from fields import *; from platedit import *
OLD,NEW,DUMP=sys.argv[1:4]
live,x0,y0,_=read(DUMP+'/15_live.raw'); empty,_,_,_=read(DUMP+'/15_0.raw'); p=Plates(OLD); T=p.things[15]
C=changed(live,empty,0,0); K={k:v for k,v in C.items() if 27<=k[0]<=31 and 50<=k[1]<=57}; print(K)
for i,t in enumerate(T):
    s=[(t.cx+j%t.cw,t.cy+j//t.cw) for j,f in enumerate(t.f) if f and K.get((t.cx+j%t.cw,t.cy+j//t.cw))==f]
    if s: print('thing',i,'known',sum(1 for f in t.f if f),'seen',s)
O=np.load('/tmp/tile15.npy') # 160 x 280: fields 28..31, 50..56
if len(sys.argv)>4: # what of the earth lies there already stays
    cx,cy,cw,ch=28,50,4,7; w=p.load(15)['w']; C8=40
    U=np.zeros((90,56),bool)
    for t in T: U[t.ay:t.ay+t.ch,t.ax:t.ax+t.cw]=True
    U[:66]=True; H=p.load(15)['h']//C8; print('rows',H); U[H:]=True
    spot=next(((x,y) for y in range(66,H-ch+1) for x in range(0,56-cw+1) if not U[y:y+ch,x:x+cw].any()),None); print('free',spot)
    if spot is None: p.grow(15,ch*C8); spot=(0,H); print('grown')
    ax,ay=spot; im=O.copy()
    # the earth that he has thrown there: from the things that show it now
    dirt=next(t for t in T if any(f and K.get((t.cx+j%t.cw,t.cy+j//t.cw))==f and (t.cx+j%t.cw,t.cy+j//t.cw)==(28,55) for j,f in enumerate(t.f)))
    old=p.image(15,(dirt.ax*C8,dirt.ay*C8,(dirt.ax+dirt.cw)*C8,(dirt.ay+dirt.ch)*C8)); X,Y=int((dirt.cx*8+64)*5),dirt.cy*40; base=p.image(15,(X,Y,X+dirt.cw*C8,Y+dirt.ch*C8)); d=old-base
    u,v=(dirt.cx-cx)*C8,(dirt.cy-cy)*C8; P=np.load('/tmp/tile15.npz')['P']; shov=np.abs(O-P).sum(2)>90
    for y in range(d.shape[0]):
        for x in range(d.shape[1]):
            a,b=v+y,u+x
            if 0<=a<im.shape[0] and 0<=b<im.shape[1] and not shov[a,b]: im[a,b]=np.clip(im[a,b]+d[y,x],0,255)
    p.put(15,ax*C8,ay*C8,im); F=[K.get((cx+i%cw,cy+i//cw),1) for i in range(cw*ch)]; print('fields',sum(1 for f in F if f>1)); T.append(Thing(cx,cy,cw,ch,ax,ay,0,F))
    p.save(NEW); cv2.imwrite('/tmp/tile_new.png',cv2.resize(im.astype(np.uint8),None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)); print('written',NEW)
