# arm.dat: the drawing of the arm, the carrier in its views, and where they are in every picture of the costumes
import struct,zlib,sys,numpy as np,cv2
from scene import *; import cels,bay as B; from room import room as board
R=cels.load('arm_cels.bin')
def key(x,y,px,on):
    h=2166136261^((x+999)&0xffffffff)^((y+999)<<12&0xffffffff)^(px.shape[1]<<22&0xffffffff); q=np.where(on,px.astype(int)+1,0).ravel().tolist()
    for v in q: h=((h^v)*16777619)&0xffffffff
    return h
pics=[]
def pic(im): im=im.clip(0,255); im=np.minimum(np.round(im/6)*6,255); pics.append(im.astype(np.uint8)); return len(pics)-1
a=A.astype(np.float32); pic(a[...,[2,1,0,3]]) # 0 the arm, premultiplied, RGB
hl=hull()[...,0]*255; hl=cv2.resize(hl,(W,800),interpolation=cv2.INTER_AREA); HX,HY,HW,HH_=210*4,100*4,90*4,50*4; m=hl[HY:HY+HH_,HX:HX+HW]; pic(np.dstack([m,m,m,m])) # 1 what stands before its foot
# 2 the carrier where it waits, with the dark around it
b=P[np.asarray(board(2)).clip(0,255)][:200,:448,::-1].astype(np.uint8)
lay=[]
for c in (0.,255.):
    o=np.full((H,W,3),c,np.float32); B.bay(o); o=cv2.GaussianBlur(o,(0,0),.75); lay.append(o[int(100*KY):int(140*KY),int(105*KX):int(190*KX)])
al=255-(lay[1]-lay[0]).mean(2); im=np.dstack([lay[0][...,::-1],al]); pic(cv2.resize(im,(im.shape[1],160),interpolation=cv2.INTER_AREA))
lk=LK.astype(np.float32); pic(lk[...,[2,1,0,3]]) # 3 the piece that hangs down
views={}
def carview(c):
    'the carrier, what of it stands before the arm, and the place where the arm holds it (in the picture)'
    k=tuple(round(float(v),1) for v in c[2:])
    if k in views: return views[k]
    X,Y,w,h,yaw,pitch,roll=c; sp=[]; a=(yaw,pitch,roll,900,700,.64,450,350); v=pig3.view(*a,ss=2,spot=sp); f=pig3.view(*a,ss=2,front=True); ys,xs=np.where(v[...,3]>90); q=np.s_[ys.min():ys.max()+1,xs.min():xs.max()+1]; hh,ww=v[q].shape[:2]; tw,th=int(round(w*4)),int(round(h*4)); out=[]
    for n,p in enumerate((v,f)):
        p=cv2.resize(p[q],(tw,th),interpolation=cv2.INTER_AREA); p[...,:3]=np.minimum(p[...,:3]*LIGHT(tw,th,yaw)*np.float32(GAIN(dict(car=c))),p[...,3:]); p=cv2.copyMakeBorder(p,2,2,2,2,cv2.BORDER_CONSTANT,value=0)
        if n: p=p[:40]
        out.append(pic(p[...,[2,1,0,3]]))
    views[k]=(out[0],(sp[0][0]-xs.min())*tw/ww/4,(sp[0][1]-ys.min())*th/hh/4,h); return views[k]
rows=[]
for (c,i),q in sorted(POSE.items()):
    car=q.get('car'); vi=-1; sx=sy=0.
    if car is not None:
        j=min(i,60)//4*4; vi,sx,sy,ch_=carview(tuple(POSE[c,j]['car'])); vh=round(ch_*4)/4
    shade=float(np.interp(i,[0,8,20],[.72,.76,1]) if c==4 else np.interp(i,[152,160,169],[1,.80,.72]))
    if c==4 and i==0: continue
    T=np.array(q['T'],float); k=q['kind']
    if k==1: T[1]+=1.2*np.clip((6-T[1])/4,0,1)
    if k==2: T=np.array([0.,0.])
    bb=q.get('B',(0,0)); held=0
    if k==1:
        held=np.hypot(*(np.array(q['B'])-(q['T']+[-1.5,43])))>1.2
        bb=(car[0]+sx-.5,car[1]-vh+sy-.5+2.5) if held else (bb[0],bb[1]-3.3)
        T[1]-=.8
    # the light on the wall behind, a part of the place: everything left of here
    left=T[0]-9 if k==0 and (c==4 or i>146) else -1.
    rows.append((key(*R[c][i]),c,k,int(vi),q['S'][0],q['S'][1],q['E'][0],q['E'][1],T[0],T[1],bb[0],bb[1],car[0] if car else 0,car[1]-vh if car else 0,left,shade))
# the first picture of the first animation is the same pose as its last
q=POSE[4,77]; rows.append((key(*R[4][0]),4,0,-1,257.,132.,*q['E'],*q['T'],0,0,0,0,-1.,1.))
raw=struct.pack('<II',len(pics),len(rows))+b''.join(struct.pack('<HH',p.shape[1],p.shape[0]) for p in pics)
body=b''
for p in pics: # every value: how it differs from the one before, plane by plane
    for k in range(4): d=p[...,k].astype(int); e=d.copy(); e[:,1:]-=d[:,:-1]; body+=(e&255).astype(np.uint8).tobytes()
for r in rows: body+=struct.pack('<Iiii12f',*r)
raw+=body; z=zlib.compress(raw,9); open('arm.dat','wb').write(b'DRA1'+struct.pack('<II',len(raw),len(z))+z)
print(len(pics),len(rows),len(set(r[0] for r in rows)),len(raw),len(z)); np.set_printoptions(suppress=True)
