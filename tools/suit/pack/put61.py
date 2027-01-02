# the turn beside the drawings at rest: the same greys, the same drawing where a film at rest begins, the old heads behind the glass. put_<p>.npz (premultiplied, canvas)
import sys,os,numpy as np,cv2
args=sys.argv[1:]; sys.argv=['x']
import suitlib; from suitlib import *
from glass import mask
import rife4
W,H=560,680; NOW=Takes('/dev/shm/t/takes_24.dat'); FILM={3:(172-1,0),}
def prem(c,a): k=a[...,None].astype(np.float32)/255; return np.dstack([c*k,a.astype(np.float32)])
def first(p,v):
    "the first drawing at rest, premultiplied"
    f='/dev/shm/t/first_%d_%d.npy'%(p,v)
    if os.path.exists(f): return np.load(f).astype(np.float32)
    t=NOW.find(p,0,v)[0]; c,a=NOW.draw(t,0,1); o=place(c[0],a[0],t); return prem(o[...,:3],o[...,3])
def curve(D,F):
    "for each brightness of a grey in the film the colour that the drawings at rest have there"
    X,Y=[],[]
    for v in range(5):
        n,O=D[v*10],F[v]; ok=(O[...,3]>250)&(n[...,3]>250); ok=cv2.erode(ok.astype(np.uint8),np.ones((5,5),np.uint8))>0; f=cv2.GaussianBlur(n[...,:3],(0,0),1.2); o=cv2.GaussianBlur(O[...,:3],(0,0),1.2); gx=lambda q:np.abs(cv2.Sobel(q.mean(2),cv2.CV_32F,1,0))+np.abs(cv2.Sobel(q.mean(2),cv2.CV_32F,0,1)); ok&=(gx(f)<12)&(gx(o)<12)&(np.ptp(f,2)<30)&(np.ptp(o,2)<30); ok[:190,:330]=False; X.append(f[ok]); Y.append(o[ok])
    x,y=np.concatenate(X),np.concatenate(Y); l=x.mean(1); d=np.abs(y.mean(1)-l); g=d<34; l,y=l[g],y[g]; K=[(0.,(0.,0.,0.))]
    for a in range(40,256,9):
        m=np.abs(l-a)<6
        if m.sum()>150: K.append((float(np.median(l[m])),tuple(np.median(y[m],0))))
    K.append((255.,(255.,253.,248.))); k=np.array([q[0] for q in K]); c=np.array([q[1] for q in K]); o=np.argsort(k); k,c=k[o],c[o]
    for i in range(3): c[:,i]=np.maximum.accumulate(c[:,i])
    return k,c
def toned(q,k,c):
    a=q[...,3:]; s=q[...,:3]/np.maximum(a/255,1e-3); l=s.mean(2); g=np.clip((44-np.ptp(s,2))/16,0,1)[...,None]; t=np.stack([np.interp(l,k,c[:,i]) for i in range(3)],2); return np.dstack([(t*g+s*(1-g)).clip(0,255)*a/255,a]).astype(np.float32)
def warm(s):
    "how much of a colour is skin: 0..1"
    h=cv2.cvtColor((s/255).clip(0,1).astype(np.float32),cv2.COLOR_RGB2HSV); H_,S_,V_=h[...,0],h[...,1],h[...,2]; return np.clip((H_-5)/5,0,1)*np.clip((33-H_)/4,0,1)*np.clip((S_-.22)/.08,0,1)*np.clip((V_-.35)/.12,0,1)
def skin(p,F,heads):
    "the skin of the turn -> the skin of the drawings at rest: by what share of the face is darker"
    X,Y=[],[]
    for v in (0,1,2):
        m=mask(v*45,less=6)>.9; a=heads[v*10]; a=a[...,:3]*255/np.maximum(a[...,3:],1); b=F[v][...,:3]*255/np.maximum(F[v][...,3:],1); X.append(a[m&(warm(a)>.9)]); Y.append(b[m&(warm(b)>.9)])
    x,y=np.concatenate(X),np.concatenate(Y); lx,ly=x.mean(1),y.mean(1); q=np.linspace(2,98,25); kx,ky=np.percentile(lx,q),np.percentile(ly,q); near=lambda c,l,k:np.array([np.median(c[np.abs(l-v)<5],0) for v in k]); cx,cy=near(x,lx,kx),near(y,ly,ky); d=cy-cx; d=cv2.GaussianBlur(d.astype(np.float32),(1,7),sigmaX=1,sigmaY=2); print(p,'skin',x.mean(0).round(),y.mean(0).round(),d[[0,12,24]].round().tolist(),flush=True); return kx,d
def gold(s):
    h=cv2.cvtColor((s/255).clip(0,1).astype(np.float32),cv2.COLOR_RGB2HSV); H_,S_=h[...,0],h[...,1]; return np.clip((H_-26)/6,0,1)*np.clip((64-H_)/6,0,1)*np.clip((S_-.3)/.14,0,1)
def visor(p,F,D):
    "the gold of the visor in the turn -> at rest"
    X,Y=[],[]
    for v in (0,1,2,3):
        out=cv2.dilate(mask(v*45,less=0),np.ones((7,7),np.uint8))<.1 if v<3 else np.ones((H,W),bool); out&=np.arange(H)[:,None]<150; f=lambda q:q[...,:3]*255/np.maximum(q[...,3:],1); a,b=f(D[v*10]),f(F[v]); X.append(a[out&(D[v*10][...,3]>250)&(gold(a)>.9)]); Y.append(b[out&(F[v][...,3]>250)&(gold(b)>.9)])
    x,y=np.concatenate(X),np.concatenate(Y); lx,ly=x.mean(1),y.mean(1); q=np.linspace(2,98,25); kx,ky=np.percentile(lx,q),np.percentile(ly,q); near=lambda c,l,k:np.array([np.median(c[np.abs(l-v)<5],0) for v in k]); d=near(y,ly,ky)-near(x,lx,kx); d=cv2.GaussianBlur(d.astype(np.float32),(1,7),sigmaX=1,sigmaY=2); print(p,'gold',x.mean(0).round(),y.mean(0).round(),flush=True); return kx,d
def gilded(o,K):
    a=o[...,3:]; s=o[...,:3]*255/np.maximum(a,1); w=(cv2.GaussianBlur(cv2.medianBlur((gold(s)*255).astype(np.uint8),5).astype(np.float32)/255,(0,0),1.0)*np.clip((170-np.arange(H,dtype=np.float32))/20,0,1)[:,None])[...,None]; l=s.mean(2); t=s+w*np.stack([np.interp(l,K[0],K[1][:,i]) for i in range(3)],2); return np.dstack([t.clip(0,255)*a/255,a]).astype(np.float32)
def quiet(o):
    "the gold without the grain of the film"
    a=o[...,3:]; s=o[...,:3]*255/np.maximum(a,1); w=cv2.GaussianBlur(cv2.erode(cv2.medianBlur((gold(s)*255).astype(np.uint8),5),np.ones((3,3),np.uint8)).astype(np.float32)/255,(0,0),.8)*np.clip((170-np.arange(H,dtype=np.float32))/20,0,1)[:,None]; m=cv2.medianBlur(cv2.medianBlur(s.clip(0,255).round().astype(np.uint8),5),5).astype(np.float32); m=cv2.GaussianBlur(m,(0,0),.7); t=s+w[...,None]*(m-s); return np.dstack([t.clip(0,255)*a/255,a]).astype(np.float32)
def teal(o):
    "what the green of the film's background left in the glass"
    a=o[...,3:]; s=o[...,:3]*255/np.maximum(a,1); r,g,b=s[...,0],s[...,1],s[...,2]; d=np.clip(np.minimum(g,b)-r-10,0,None)*np.clip((g-b+18)/10,0,1)*np.clip((210-np.arange(H,dtype=np.float32))/10,0,1)[:,None]; t=np.stack([r,g-.85*d,b-.55*d],2); return np.dstack([t.clip(0,255)*a/255,a]).astype(np.float32)
def faced(o,K):
    a=o[...,3:]; s=o[...,:3]*255/np.maximum(a,1); w=cv2.GaussianBlur(warm(s).astype(np.float32),(0,0),.6)[...,None]; l=s.mean(2); t=s+w*np.stack([np.interp(l,K[0],K[1][:,i]) for i in range(3)],2); return np.dstack([t.clip(0,255)*a/255,a]).astype(np.float32)
def mid(a,b,t,hard):
    if not hard: return rife4.mid4(a,b,t)[0]
    "one drawing or the other, not both: no ghosts"
    h,w=a.shape[:2]; f=lambda q:q[...,:3]+rife4.BGR_*(1-q[...,3:]/255); rife4.REC.clear(); o=rife4.rife.mid(f(a),f(b),t); f0,f1=rife4.REC[-2],rife4.REC[-1]; w0,w1=rife4.go(a,f0,h,w),rife4.go(b,f1,h,w); d=f(w0)-f(w1); n=(d*d).sum(2); m=((o-f(w1))*d).sum(2)/(n+12); m=np.where(n>60,m,1-t).clip(0,1).astype(np.float32); k=cv2.GaussianBlur((n>60).astype(np.float32),(0,0),5)+1e-3; m=cv2.GaussianBlur(m*(n>60),(0,0),5)/k; m=np.where(k>.02,m,1-t); m=np.clip((m-.5)*6+.5,0,1)[...,None]; r=(w0*m+w1*(1-m)).clip(0,255); r[...,:3]=np.minimum(r[...,:3],r[...,3:]); return r
def bare(q,j):
    "from behind: no skin behind the glass, and the visor is gold up to its end"
    a=q[...,3:]; s=q[...,:3]*255/np.maximum(a,1); h=cv2.cvtColor((s/255).clip(0,1).astype(np.float32),cv2.COLOR_RGB2HSV); H_,S_,V_=cv2.split(h); Y,X=np.mgrid[:H,:W].astype(np.float32); z=((H_>7)&(H_<31)&(S_>.3)&(V_>.25)&(Y<190)).astype(np.uint8); z=cv2.morphologyEx(z,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)); n,l,st,ce=cv2.connectedComponentsWithStats(z); R=q.copy(); said=[]; red=cv2.dilate((((H_<7)|(H_>348))&(S_>.55)&(Y<190)).astype(np.uint8),np.ones((5,5),np.uint8))>0
    for i in range(1,n):
        if st[i,4]<14: continue
        m=l==i; x0,y0=st[i,0],st[i,1]
        if (red&m).sum()>.25*m.sum(): continue
        if ce[i,1]>100 and ce[i,0]<250: # a strip of the face: the glass goes on there
            m=cv2.dilate(m.astype(np.uint8),np.ones((5,5),np.uint8)); ys,xs=np.nonzero(m); said.append(('face',int(st[i,4])))
            for y in np.unique(ys):
                x=xs[ys==y]; lo,hi=x.min(),x.max(); src=q[y,max(0,lo-6):max(1,lo-1)].mean(0); k=np.clip((hi+1-np.arange(lo,hi+1))/2.,0,1)[:,None]; R[y,lo:hi+1]=R[y,lo:hi+1]*(1-k)+src*k
        else: # the far end of the visor
            m=cv2.GaussianBlur(cv2.dilate(m.astype(np.uint8),np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.7)[...,None]; g=cv2.cvtColor(cv2.merge([np.full_like(H_,42.),np.clip(S_*1.1,0,.8),V_]),cv2.COLOR_HSV2RGB)*255; R[...,:3]=R[...,:3]*(1-m)+g*a/255*m; said.append(('visor',int(st[i,4])))
    if said: print('  ',j,said,flush=True)
    return R
def final(p):
    D=np.load('/dev/shm/t/new_%d.npz'%p)['D'].astype(np.float32); F=[first(p,v) for v in range(5)]; k,c=curve(D,F); print(p,'curve',[(round(a),[round(v) for v in b]) for a,b in zip(k,c)],flush=True); V=visor(p,F,D); D=np.stack([gilded(toned(quiet(q),k,c),V) for q in D])
    t=s.find(p,9,0)[0]; C,A=s.draw(t); heads={}
    for j in range(41):
        if j%10==0 and j<30 or j*4.5<=126: o=place(C[j],A[j],t); heads[j]=prem(o[...,:3],o[...,3])
    K=skin(p,F,heads)
    def head(j):
        if j in heads and j%10: m=mask(j*4.5)[...,None]; D[j]=D[j]*(1-m)+faced(heads[j],K)*m
    for j in range(29,41): D[j]=bare(D[j],j)
    for v in range(5): D[v*10]=F[v]
    for j in (2,8,13,17,23,28): head(j)
    def between(a,b,hard=0):
        for j in range(a+1,b): D[j]=mid(D[a],D[b],(j-a)/(b-a),hard); head(j)
    between(0,2); between(8,10); between(10,13); between(17,20); between(20,23); between(28,30,1); between(30,32); between(38,40,1)
    for j in (3,4,5,6,7,14,15,16,24,25,26,27): head(j)
    for j in range(41):
        if j%10: D[j]=teal(D[j])
    return D
if __name__=='__main__':
    for p in map(int,args): np.savez_compressed('/dev/shm/t/put_%d.npz'%p,D=final(p).round().clip(0,255).astype(np.uint8))
    os._exit(0)
