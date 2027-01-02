"how clear the face of each drawing is: -> sharp.pkl  {film: array}"
from strip import *
def one(i):
    T_=Takes(); t=T_.T[i]; F=Film(T_,t); D=DD[i]; n=t['n']; o=np.zeros((n,3),np.float32)
    for j in range(n):
        c,x,y=F.q[j]; m=D['m'][j,2]
        if m.any(): u=np.linalg.inv(A3(m))@[64,66,1]; hx,hy=u[0]-x,u[1]-y
        else: hx,hy=F.h[j]-(x,y); hy+=0
        pad=cv2.copyMakeBorder(c,80,80,80,80,cv2.BORDER_CONSTANT,value=(0,0,0,0)); a,b=int(round(hx))+80,int(round(hy))+80; q=pad[max(0,b-30):b+34,max(0,a-34):a+34].astype(np.float32)
        if q.shape[0]<40 or q.shape[1]<40: continue
        al=cv2.erode((q[...,3]>250).astype(np.uint8),np.ones((5,5),np.uint8))>0; g=cv2.cvtColor(q[...,:3].clip(0,255).astype(np.uint8),cv2.COLOR_RGB2GRAY).astype(np.float32); s=q[...,0]-q[...,2]; sk=al&(q[...,0]>120)&(s>50)
        L=np.abs(cv2.Laplacian(g,cv2.CV_32F,ksize=3)); dark=cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,np.ones((7,7),np.uint8)); near=cv2.dilate(sk.astype(np.uint8),np.ones((5,5),np.uint8))>0; z=al&near
        if z.sum()<300: continue
        o[j]=(np.percentile(L[z],97),np.percentile(dark[z],97),z.mean())
    return i,o
if __name__=='__main__':
    O=pickle.load(open('/dev/shm/m/bake.pkl','rb')); DD={f['id']:f for f in pickle.load(open('faces.pkl','rb'))}; T=Takes()
    with mp.Pool(2) as Q: R=dict(Q.imap_unordered(one,sorted(O),chunksize=3))
    pickle.dump(R,open('sharp.pkl','wb'))
    a=np.concatenate([r for r in R.values()]); print(np.percentile(a[a[:,2]>0],[1,5,10,25,50,75,90],axis=0))
