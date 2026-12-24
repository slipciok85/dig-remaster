# every room with its lights: python3 marks.py -> /tmp/sut/mk*.jpg
import pickle,cv2,numpy as np
from lights import L,SUN
O=pickle.load(open('final.pkl','rb')); T=[]
for k,o in sorted(O.items()):
    im=o['img'].astype(np.float32)[...,::-1]; im=(im*1.25).clip(0,255).astype(np.uint8).copy() if im.max()>2 else (im*255*1.25).clip(0,255).astype(np.uint8).copy()
    for l in L.get(k,[]): cv2.circle(im,(int(l[0]),int(l[1])),7,(255,255,255),1); cv2.circle(im,(int(l[0]),int(l[1])),int(l[3]),(0,255,255),1); cv2.putText(im,l[2]+str(l[4]),(int(l[0])+6,int(l[1])),0,.35,(0,255,0),1)
    h=150; s=h/im.shape[0]; im=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
    t=np.zeros((166,im.shape[1]+4,3),np.uint8); t[16:,2:-2]=im; cv2.putText(t,f'{k} {im.shape[1]/s:.0f} sun{SUN.get(k,"")}'.replace(' ',' ') if k in SUN else f'{k} {o["w"]}'+('' if k in L else ' NONE'),(3,12),0,.42,(0,255,255),1); T.append(t)
rows=[]; row=[]; W=0
for t in T:
    if W+t.shape[1]>2000 and row: rows.append(row); row=[]; W=0
    row.append(t); W+=t.shape[1]
rows.append(row); M=[]
for r in rows:
    a=np.hstack(r); a=a[:,:2000]; M.append(np.pad(a,((0,0),(0,2000-a.shape[1]),(0,0))))
for i in range(0,len(M),9): cv2.imwrite(f'/tmp/sut/mk{i//9}.jpg',np.vstack(M[i:i+9]))
print(len(T),len(M),[k for k in O if k not in L and k not in SUN])
