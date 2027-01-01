"""Low takes the bone from behind his back (act_low_slant28.0): what was seen of it for a single drawing, a crumb beside his hand and a piece between his legs, is taken away
python3 behind.py [sheet.jpg]   the piece comes from the drawing after it, in which nothing is there"""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2
F='/home/claude/work/drawn/out/act_low_slant28.0.npz'
z=np.load(F); D=z['D'].copy()
#      drawing: (the one it is taken from, left, right, top, bottom)
for n,(m,a,b,c,d) in {31:(32,374,402,378,420),33:(34,288,330,380,466)}.items():
    p,q=D[n][c:d,a:b],D[m][c:d,a:b]; bone=(p[...,3]>8)&(q[...,3]<8) # something is here that is gone one drawing later
    bone=cv2.dilate(bone.astype(np.uint8),np.ones((5,5),np.uint8))>0; print(n,'taken away',int(bone.sum()),'and what moves besides',float(np.abs(p.astype(int)-q)[~bone].mean()))
    p[bone]=q[bone]
if len(sys.argv)>1:
    T=[]
    for n in (30,31,32,33,34,35):
        f=D[n][226:551,113:454].astype(np.float32); al=f[...,3:]/255; T.append((f[...,2::-1]*al+np.float32((60,90,70))*(1-al)).astype(np.uint8))
    cv2.imwrite(sys.argv[1],np.hstack(T),[1,92])
np.savez_compressed(F,**{**{k:z[k] for k in z.files},'D':D}); print('written')
