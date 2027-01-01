"""Brink looks down behind the claws of the machine (scene 308) without the computer that he takes out of his pocket in act_brink_slant6.2: seven drawings more, his head from drawings 9 to 17 on the body of drawing 9
python3 look.py [sheet.jpg]   54 ... 60 are his head bowing down little by little (9, 10, 11, 12, 13, 14, 17)"""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2
F='/home/claude/work/drawn/out/act_brink_slant6.2.npz'
z=np.load(F); D,J=z['D'],z['J']
if len(D)!=54: sys.exit('%d drawings: done already'%len(D))
H,W=D.shape[1:3]; m=np.zeros((H,W),np.uint8)
# the head, the neck and the collar down to where the shirt begins
cv2.fillPoly(m,[np.int32([(150,0),(360,0),(360,96),(312,112),(308,132),(292,150),(262,150),(236,146),(218,140),(204,118),(150,96)])],255); m=cv2.GaussianBlur(m,(0,0),1.6).astype(np.float32)[...,None]/255
def put(a,b):
    "a where the mask is, b elsewhere (straight colours)"
    p,q=a.astype(np.float32),b.astype(np.float32); A=p[...,3:]*m; B=q[...,3:]*(1-m); al=A+B
    return np.concatenate([(p[...,:3]*A+q[...,:3]*B)/np.maximum(al,1e-3),al],2).round().clip(0,255).astype(np.uint8)
E,K=list(D),list(J)
for k in (9,10,11,12,13,14,17):
    E.append(put(D[k],D[9]) if k!=9 else D[9].copy()); j=J[9].copy(); j[:7]=J[k][:7]; K.append(j)
if len(sys.argv)>1:
    T=[]
    for n in range(54,61):
        f=E[n][0:330,100:420].astype(np.float32); al=f[...,3:]/255; T.append((f[...,2::-1]*al+np.float32((60,120,170))*(1-al)).astype(np.uint8))
    cv2.imwrite(sys.argv[1],np.hstack(T),[1,92])
if '--try' not in sys.argv:
    np.savez_compressed(F,D=np.stack(E),J=np.stack(K).astype(np.float32),t=np.arange(len(E),dtype=float),box=z['box']); print(len(E),'drawings')
