# new right sides for the rooms given, several tries side by side -> /tmp/sut/rd.jpg
import sys,types; sys.modules["try2"]=types.ModuleType("try2"); sys.path[:0]=["../depth"]
import pickle,numpy as np,cv2,paint as p
D=p.rooms(); M=pickle.load(open('maps.pkl','rb')); B=p.B; T=[]; OUT={}
def guesses(im,now):
    h=im.shape[0]; m=im[:,::-1][:,2:2+B].astype(np.float32); yy,xx=np.mgrid[0:h,0:B].astype(np.float32)
    yield 'now',None
    yield 'again',now
    yield 'mirror',m
    # turned round, bent down and a little wider further out
    yield 'bent',cv2.remap(m,xx*.75+4*np.sin(yy/17),yy-10*(xx/B)**1.3*np.sin(yy/h*3.14)-3*np.sin(xx/9),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    # the stretch before it, not turned round, meeting it softly
    s=im[:,-B-46:-46].astype(np.float32); w=np.clip(xx/14,0,1)[...,None]
    yield 'mix',.5*m+.5*now.astype(np.float32)
for a_ in sys.argv[1:]:
    k,sd=int(a_[:-1]),a_[-1]; pal,ix=D[k]; w,l,r=M[k]; W=ix.shape[1]
    if sd=='L': ix=ix[:,::-1].copy(); r=l[:,::-1].copy()
    im=pal[ix]; now=pal[np.where(r<=p.ROUND,p.ROUND-r,r)]
    for name,g in guesses(im,now):
        q=r if g is None else p.half(pal,ix,guess=g.astype(np.float32).clip(0,255))
        OUT[k,sd,name]=q if sd=='R' else np.ascontiguousarray(q[:,::-1]); y=pal[np.concatenate([ix[:,-122-p.IN:-p.IN],np.where(q<=p.ROUND,p.ROUND-q,q)],1)].astype(np.uint8); t0=max(0,y.shape[0]-200); y=y[t0:]; y=y[:,::-1] if sd=='L' else y; y=np.pad(y,((14,200-y.shape[0]),(0,4),(0,0))).copy(); y[8:13,122 if sd=='R' else 64]=255; cv2.putText(y,f'{a_} {name}',(3,10),0,.35,(255,255,0),1); T.append(y)
n=10; H=[np.hstack(T[i:i+n]) for i in range(0,len(T),n)]; H[-1]=np.pad(H[-1],((0,0),(0,H[0].shape[1]-H[-1].shape[1]),(0,0))); cv2.imwrite('/tmp/sut/rd.jpg',np.vstack(H)[...,::-1],[1,93]); f='/tmp/rd.pkl'; A=pickle.load(open(f,'rb')) if __import__('os').path.exists(f) else {}; A.update(OUT); pickle.dump(A,open(f,'wb'))
