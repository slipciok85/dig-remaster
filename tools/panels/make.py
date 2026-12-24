# the painted panels beside the movies -> 1400 gate narrow, 1401 gate wide, 1402 ship narrow, 1403 ship wide: the side that touches the movie comes first
import numpy as np,cv2,os
D=os.path.dirname(os.path.abspath(__file__)); IDS={'gate_s':1400,'gate_w':1401,'ship_s':1402,'ship_w':1403}
def one(n,H=1000):
    a=cv2.imread(f'{D}/{n}.png').astype(np.float32); h,w=a.shape[:2]; g=a.max(2); dark=(cv2.GaussianBlur(g,(0,0),1.2)<16).astype(np.uint8); k,l,s,_=cv2.connectedComponentsWithStats(dark); out=np.zeros(k,bool)
    for i in range(1,k): out[i]=s[i,0]==0 or s[i,0]+s[i,2]==w
    on=(~out[l]).astype(np.float32); on=cv2.erode(on,np.ones((3,3))); al=cv2.GaussianBlur(on,(0,0),1.); on_=on>.5
    L=np.array([np.where(r)[0][[0,-1]] for r in on_]); bl,br=np.percentile(L[:,0],88),np.percentile(L[:,1],12) # the body without its crystals
    x0,x1=int(bl)-4,int(L[:,1].max())+6; q=np.dstack([a,al*255])[:,x0:x1]; q=cv2.resize(q,(round((x1-x0)*H/h),H),interpolation=cv2.INTER_AREA)[:,::-1]
    # under the soft edge its own colours go on
    m=(q[...,3:]>128).astype(np.float32); c=q[...,:3]*m; f=cv2.GaussianBlur(c,(0,0),4)/np.maximum(cv2.GaussianBlur(m,(0,0),4),1e-3)[...,None]; q[...,:3]=np.where(m>0,q[...,:3],f)
    q[...,:3]*=q[...,3:]/255 # multiplied
    r=q[...,[2,1,0,3]].clip(0,255).round().astype(np.uint8); r[...,:3]=(r[...,:3].astype(np.uint16)+2>>2<<2).clip(0,252); body=(x1-br)/h; print(n,r.shape,'starts %.4f wide %.4f of the height'%(body,(br-bl)/h)); return r
def pictures(): return {IDS[n]:one(n) for n in IDS}
if __name__=='__main__':
    P=pictures(); v=np.hstack([np.pad(p[...,:3].astype(np.float32)*(p[...,3:]/255.)+90*(1-p[...,3:]/255.),((0,0),(20,20),(0,0))) for p in P.values()]); cv2.imwrite('/tmp/q.jpg',v[...,::-1])
