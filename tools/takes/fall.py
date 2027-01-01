"""what falls from Low's shovel goes on falling, and where he rests nothing hangs in the air: three drawings more in act_low_slant35.3, made of drawing 20 (the same man, the same shovel)
python3 fall.py [sheet.jpg]   the clip as earth.py makes it has 23 drawings; 21 and 22 of those become 24 and 25"""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2
F='/home/claude/work/drawn/out/act_low_slant35.3.npz'
z=np.load(F); D,J,box=z['D'],z['J'],z['box']
if len(D)!=23: sys.exit('%d drawings: done already'%len(D))
q=D[20]; H,W=q.shape[:2]; yy,xx=np.mgrid[:H,:W]
loose=(xx<90)&(yy<482)|(xx<46)&(yy<508)                               # crumbs, and what the edge of the film left of them
lump=((xx<=50)&(yy>=508))|((xx<=57)&(yy>=561))       # and the piece at the tip of the blade
body=q.copy(); body[loose|lump]=0
# the edge of the blade where the piece lay
line=np.zeros((H*4,W*4),np.uint8); cv2.polylines(line,[(np.float32([(59,508),(54,518),(51,532),(50,546),(51,557),(55,560)])*4).round().astype(np.int32).reshape(-1,1,2)],False,255,9,cv2.LINE_AA)
l=cv2.resize(line,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)[...,None]/255; a=body[...,3:].astype(np.float32)/255; out=l+a*(1-l); rgb=(np.float32((18,14,22))*l+body[...,:3].astype(np.float32)*a*(1-l))/np.maximum(out,1e-4); body=np.concatenate([rgb,out*255],2).round().clip(0,255).astype(np.uint8)
def piece(m,small=12):
    p=q.copy(); p[~m]=0; p[:505,:24]=0; n,lab,st,_=cv2.connectedComponentsWithStats((p[...,3]>60).astype(np.uint8),connectivity=8)
    for k in range(1,n):
        w,h,s=st[k,2],st[k,3],st[k,4]; red=(p[lab==k][:,0]>30).mean()
        if s<small or red<.25: p[lab==k]=0           # only an outline
    p[(lab==0)]=0; return p
P,L=piece(loose),piece(lump)
def over(d,p,dx,dy):
    s=np.zeros_like(p); h=H-dy; s[dy:,max(0,dx):W+min(0,dx)]=p[:h,max(0,-dx):W-max(0,dx)]; a=s[...,3:].astype(np.float32)/255; b=d[...,3:].astype(np.float32)/255; o=a+b*(1-a)
    return np.concatenate([(s[...,:3]*a+d[...,:3]*b*(1-a))/np.maximum(o,1e-4),o*255],2).round().clip(0,255).astype(np.uint8)
def falls(lumpY,looseY,gone=0):
    d=over(over(body,L,-2,lumpY),P,-1,looseY)
    if gone: g=box[3]*0+(-box[1]); d[int(g)+4:,:64]=0     # below the ground nothing is seen of it
    return d
E=list(D[:21])+[falls(34,46),falls(74,112,1),body]+list(D[21:]); K=list(J[:21])+[J[20]]*3+list(J[21:])
# no empty outlines at the edge of the film
k=q.copy(); k[loose]=0; E[20]=over(k,P,0,0)
for i in (16,17,18,19):
    d=E[i]=D[i].copy(); n,lab,st,_=cv2.connectedComponentsWithStats((d[...,3]>24).astype(np.uint8),connectivity=8)
    for j in range(1,n):
        if st[j,2]*st[j,3]<2500 and (d[lab==j][:,0]>30).mean()<.25: d[lab==j]=0
    e=d[:,:24]; e[(e[...,0]<34)&(np.abs(np.arange(24)-20)<4)[None]]=0
np.savez_compressed(F,D=np.stack(E),J=np.stack(K).astype(np.float32),t=np.arange(len(E),dtype=float),box=box); print(len(E),'drawings')
