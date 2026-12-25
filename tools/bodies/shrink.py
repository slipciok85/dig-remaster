"suits.dat smaller: colours of fully transparent pixels cleared, tiny noise removed from flat fields"
import sys,sd,numpy as np,cv2,zlib,os
h,A,P,t=sd.load(); old=sum(len(a['z']) for a in A); new=0; worst=0
O=sd.load('/home/claude/work/bodies/suits.v295')[1]; ch=0
for i,a in enumerate(A):
    if i<len(O) and O[i]['z']==a['z']: new+=len(a['z']); continue
    ch+=1; px=sd.pic(a).copy()
    n=px.shape[0]
    for s in range(n):
        q=px[s]; al=q[...,3]; al[al<6]=0; al[al>249]=255; q[al==0]=0
        c=q[...,:3].astype(np.int16)
        c=((c+2)//4*4).clip(0,255); q[...,:3]=np.where(al[...,None]>0,c,0)
    z=sd.pack(px); b=len(a['z'])
    if len(z)<b: a['z']=z
    new+=len(a['z'])
print(ch,'changed pictures',old,'->',new); sd.save('/tmp/suits.new',h,A,P,t); print(os.path.getsize('/tmp/suits.new'))
