# stage 2: the old heads behind the new glass, the colours of the game's drawings. turn_<p>.npz (straight colours, canvas)
from heads60 import *
from glass import mask,outline
def prem(c,a): k=a[...,None].astype(np.float32)/255; return np.dstack([c*k,a.astype(np.float32)])
def tones(p,D):
    "one line for each colour, from the film to the drawings at rest, by what is grey and white and lies at the same place"
    X=[[],[],[]]; Y=[[],[],[]]
    for v in (0,1,2,3):
        t=s.find(p,0,v)[0]; c,a=s.draw(t,0,1); O=place(c[0],a[0],t); n=D[v*10]; ok=(O[...,3]>250)&(n[...,3]>250); ok=cv2.erode(ok.astype(np.uint8),np.ones((5,5),np.uint8))>0; f=cv2.GaussianBlur(n[...,:3],(0,0),1.5); o=cv2.GaussianBlur(O[...,:3],(0,0),1.5); gx=lambda q:np.abs(cv2.Sobel(q.mean(2),cv2.CV_32F,1,0))+np.abs(cv2.Sobel(q.mean(2),cv2.CV_32F,0,1)); ok&=(gx(f)<14)&(gx(o)<14)&(np.ptp(f,2)<34)&(np.ptp(o,2)<34); ok[:200]=False
        for k in range(3): X[k].append(f[ok][:,k]); Y[k].append(o[ok][:,k])
    K=[]
    for k in range(3):
        x,y=np.concatenate(X[k]),np.concatenate(Y[k])
        for _ in range(6): a,b=np.polyfit(x,y,1); r=np.abs(a*x+b-y); g=r<max(5,np.percentile(r,75)); x,y=x[g],y[g]
        K.append((a,b))
    return np.float32(K)
def final(p):
    D=np.load('/dev/shm/t/new_%d.npz'%p)['D'].astype(np.float32); K=tones(p,D); print(p,'tones',np.round(K,3).tolist()); t=s.find(p,9,0)[0]; C,A=s.draw(t); R=[]
    for j in range(41):
        a=D[j][...,3]; k=np.maximum(a[...,None]/255,1e-3); c=D[j][...,:3]/k; grey=np.clip((46-np.ptp(c,2))/16,0,1)[...,None] # what is red, gold or skin keeps its colour
        c=(c*K[:,0]+K[:,1])*grey+c*(1-grey); q=prem(c.clip(0,255),a)
        if j*4.5<=126: o=place(C[j],A[j],t); o=prem(o[...,:3],o[...,3]); m=mask(j*4.5)[...,None]; q=q*(1-m)+o*m
        R.append(q)
    return np.stack(R)
def straight(q): a=q[...,3:]; return np.dstack([np.where(a>0,q[...,:3]*255/np.maximum(a,1),0).clip(0,255),np.where(a<6,0,a)]).round().astype(np.uint8)
if __name__=='__main__':
    for p in map(int,sys.argv[1:]):
        R=final(p); np.savez_compressed('/dev/shm/t/put_%d.npz'%p,D=R.round().clip(0,255).astype(np.uint8))
        L=[]
        for j in range(0,29,2): L.append((R[j][...,:3]+BG*(1-R[j][...,3:]/255)).clip(0,255).astype(np.uint8)[40:210,176:396,::-1])
        while len(L)%5: L.append(L[0]*0)
        cv2.imwrite('/dev/shm/t/put%d.jpg'%p,cv2.resize(np.vstack([np.hstack(L[i:i+5]) for i in range(0,len(L),5)]),None,fx=1.7,fy=1.7,interpolation=cv2.INTER_CUBIC),[1,93])
