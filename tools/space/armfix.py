from PIL import Image
import numpy as np, cv2
D=6; x,y,w,h=151,61,119,84; ox,oy=x*D,y*D
P=cv2.imread('/home/claude/work/plate/hd/2.png')
L=np.frombuffer(open('layer.raw','rb').read(),np.uint8).reshape(h*D,w*D,4)
A=np.zeros(P.shape[:2],np.uint8); A[oy:oy+h*D,ox:ox+w*D]=L[:,:,3]
solid=(A>128).astype(np.uint8)
nx,ny=0.548,-0.837
# what lies within so many pixels above the drawn arm
up=np.zeros_like(solid)
for d in range(1,23):
    M=np.float32([[1,0,nx*d],[0,1,ny*d]])
    up|=cv2.warpAffine(solid,M,(P.shape[1],P.shape[0]),flags=cv2.INTER_NEAREST)
band=(up>0)&(A<250)
# only along the tubes, from the collar to the foot
yy,xx=np.indices(A.shape); band&=(xx>=1000)&(xx<=1460)
# filled from what is beside the arm, never from the arm itself
arm=cv2.dilate(solid,np.ones((3,3),np.uint8))
mask=((arm>0)|band).astype(np.uint8)*255
F=cv2.inpaint(P,mask,7,cv2.INPAINT_TELEA)
O=P.copy(); O[band]=F[band]
lum=P.astype(float).mean(2)
# where there is open sky beyond, it is sky: no streaks from a star or a white rim nearby
ys,xs=np.nonzero(band)
for py,px in zip(ys,xs):
    far=[(int(py+ny*d+.5),int(px+nx*d+.5)) for d in (23,27,32,38)]
    v=sorted(far,key=lambda q:lum[q])
    if max(lum[far[0]],lum[far[1]])<28: O[py,px]=P[v[0]]
# the corner of the wing that the arm lies across; and no halo of a star cut in half
for py,px in zip(ys,xs):
    if py>=578+(px-1283)*0.02 and px>=1262+(py-578)*1.4: O[py,px]=F[py,px]
    elif px<1262 and py>500 and lum[py,px]<130:
        far=[(int(py+ny*d+.5),int(px+nx*d+.5)) for d in (32,38,44)]
        O[py,px]=P[min(far,key=lambda q:lum[q])]
print(band.sum())
cv2.imwrite('erased.png',O)
np.save('band.npy',band)
l=Image.frombytes('RGBa',(w*D,h*D),L.tobytes()).convert('RGBA')
b=Image.open('erased.png').convert('RGBA'); b.alpha_composite(l,(ox,oy))
for n,box in (('z1',(960,420,1180,600)),('z2',(1140,540,1360,720))):
    a=Image.open('/home/claude/work/plate/hd/2.png').convert('RGBA'); a.alpha_composite(l,(ox,oy))
    S=Image.new('RGB',(448,180),(255,0,255)); S.paste(a.crop(box).convert('RGB'),(0,0)); S.paste(b.crop(box).convert('RGB'),(228,0))
    S.resize((1344,540),0).save(n+'.png')
b.crop((900,380,1600,850)).resize((1400,940),0).save('s3.png')

import struct
ys,xs=np.nonzero(band)
with open('/home/claude/work/testdata/armfix.dat','wb') as f:
    f.write(b'DRAF'+struct.pack('<III',P.shape[1],P.shape[0],len(ys)))
    for py,px in zip(ys,xs):
        b,g,r=O[py,px]; f.write(struct.pack('<IBBB',py*P.shape[1]+px,r,g,b))
