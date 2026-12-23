# What stands in front of everybody at the lower edge, in rooms where the camera moves: it glides a little faster there.
import numpy as np,cv2,struct,os
from rooms import load
R=None
def near(k,w,img):
    m=mask(k,w,img); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((15,15),np.uint8)); p=np.pad(m,((0,60),(0,0)),'edge'); p=np.pad(p,((0,0),(60,60)),'edge').astype(np.float32); return np.round(cv2.GaussianBlur(p,(0,0),9)[:200,60:60+w]*15).astype(np.uint8)
def mask(k,w,img):
    global R
    o=np.zeros((200,w),np.uint8)
    if k>=120:
        f='/home/claude/work/plus/room.bin' if k==120 else '/home/claude/work/nowa/place%d.bin'%k
        d=open(f,'rb').read(); pw,ph=struct.unpack('<hh',d[:4]); m=np.frombuffer(d[-pw*ph:],np.uint8).reshape(ph,pw); return (m>0).astype(np.uint8)[:200,:w]
    if k not in(18,30,48): return o
    R=R or load(); z=(R[k]['z'][:200,:w]>0).astype(np.uint8); y=np.mgrid[0:200,0:w][0]
    if k==48: z=z&(y>150)
    if k==68: z=z&(y>112)&(cv2.GaussianBlur(img.max(2),(0,0),2)<95)
    z=cv2.morphologyEx(z.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)); n,l,st,_=cv2.connectedComponentsWithStats(z)
    for i in range(1,n):
        if st[i,1]+st[i,3]>=199 and st[i,4]>150: o[l==i]=1
    return o
if __name__=='__main__':
    import pickle
    O=pickle.load(open('final.pkl','rb')); rows=[]
    for k in(18,30,48,68,120,121,123):
        im=O[k]['img'].copy(); m=mask(k,O[k]['w'],im); im[m>0]=im[m>0]//2+np.array([0,120,0],np.uint8); rows.append(np.pad(im,((0,0),(0,680-im.shape[1]),(0,0)))); print(k,m.mean())
    cv2.imwrite('/tmp/near.png',np.vstack(rows)[...,::-1])
