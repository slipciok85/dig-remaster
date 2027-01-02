# the turning films with the new pack: 174, 77, 252 in 41 drawings, 409 in 121. blocks_<film>.pkl
import sys,pickle,time,os,subprocess,struct
from suitlib import *
import scipy.ndimage as nd
W_='/home/claude/work/suitpack/'; W,H=560,680
src=open('/home/claude/dig-page/tools/takes/pack.py').read(); exec(src[src.index('def frame(q):'):src.index('def takes(name):')])
src=open('/home/claude/dig-page/tools/takes/lips/repack.py').read(); exec(src[src.index('def yuv(c):'):src.index('def tips(')])
def straight(q): a=q[...,3:]; return np.dstack([np.where(a>0,q[...,:3]*255/np.maximum(a,1),0).clip(0,255),np.where(a<6,0,a)]).round().astype(np.uint8)
def boxed(q,t):
    x=300+t['x0']; y=620+t['y0']; z=straight(q); o=np.zeros((t['h'],t['w'],4),np.uint8); y1,x1=min(H,y+t['h']),min(W,x+t['w']); o[:y1-y,:x1-x]=z[y:y1,x:x1]; return o
def inbox(q,t,r=192.):
    "the far knee passes the box of the film by a few points: the legs are pressed together there by as much"
    a=q[...,3]>20; x0=300+t['x0']+1; xs=np.nonzero(a.any(0))[0]; x1=int(xs[0])
    if x1>=x0: return q
    X,Y=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32)); k=(r-x1)/(r-x0); u=np.clip((Y-330)/50,0,1); u=u*u*(3-2*u); src=np.where(X<r,r-(r-X)*k,X); return cv2.remap(q,(X+(src-X)*u).astype(np.float32),Y,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT).clip(0,255)
def nogreen(q): q=q.copy(); q[...,1]=np.minimum(q[...,1],np.maximum(q[...,0],q[...,2])+1.5*q[...,3]/255); return q
def put(i,Q):
    t=s.T[i]; Q=[inbox(q,t) for q in Q]; assert len(Q)==t['n'],(len(Q),t['n']); D=[boxed(q,t) for q in Q]; lost=max(float((z[...,3]>40).sum()-(o[...,3]>40).sum()) for z,o in zip(Q,D)); b=[pack_(np.stack(D[k:k+12])) for k in range(0,len(D),12)]; pickle.dump(b,open(W_+'blocks_%d.pkl'%i,'wb')); print(i,len(D),sum(len(x) for g in b for x in g),int(t['off'][-1]-t['off'][0]),'lost',lost,flush=True)
if __name__=='__main__':
    for p,i in ((3,174),(4,77),(5,252)):
        D=[nogreen(q) for q in np.load('/dev/shm/t/put_%d.npz'%p)['D'].astype(np.float32)]; put(i,D)
        if p==3: L=D
    import rife4
    R=[]
    for j in range(40): R+=[L[j],nogreen(rife4.mid4(L[j],L[j+1],1/3)[0]),nogreen(rife4.mid4(L[j],L[j+1],2/3)[0])]
    R.append(L[40]); np.savez_compressed('/dev/shm/t/fine.npz',D=np.stack(R[::6]).round().clip(0,255).astype(np.uint8)); put(409,R); print('turns done',flush=True); os._exit(0)
