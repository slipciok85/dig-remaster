# the old pictures, large, with their numbers: python3 viewold.py costume list cols scale
import sys; a_=sys.argv[1:]; sys.argv=['x']
from allf import *
F,_,_=pickle.load(open('f2.pkl','rb')); C=int(a_[0]); ix=[i for r in a_[1].split(',') for i in range(int(r.split('-')[0]),int(r.split('-')[-1])+1)]; nc=int(a_[2]); S=int(a_[3]); T=[]
for i in ix:
    f=F[C][i]; yy,xx=np.where(f[4]); im=np.where(f[4][...,None],PL[f[3]],np.float32([112,72,100]))[yy.min():yy.max()+1,xx.min():xx.max()+1].clip(0,255).astype(np.uint8); im=cv2.resize(im,None,fx=S,fy=S,interpolation=cv2.INTER_NEAREST); T.append((i,im))
H=max(t.shape[0] for _,t in T)+14; W=max(t.shape[1] for _,t in T)+4; o=[]
for i,t in T: c=np.zeros((H,W,3),np.uint8); c[14:14+t.shape[0],:t.shape[1]]=t; cv2.putText(c,str(i),(1,11),0,.4,(255,255,0),1); o.append(c)
while len(o)%nc: o.append(o[0]*0)
cv2.imwrite('/tmp/sut/old.jpg',np.vstack([np.hstack(o[i:i+nc]) for i in range(0,len(o),nc)])[...,::-1])
