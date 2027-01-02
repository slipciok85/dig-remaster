# all drawings at rest with the new pack, packed for takes.dat: blocks_<film>.pkl in suitpack
from front60 import *
import back60,re,struct,time,os,subprocess,multiprocessing as mp
import scipy.ndimage as nd
src=open('/home/claude/dig-page/tools/takes/pack.py').read(); exec(src[src.index('def frame(q):'):src.index('def takes(name):')])
src=open('/home/claude/dig-page/tools/takes/lips/repack.py').read(); exec(src[src.index('def yuv(c):'):src.index('def tips(')])
def red_button(q):
    "the button on his stick is red, from everywhere"
    a=q[...,3:]/255; c=q[...,:3]/np.maximum(a,1e-3); r,g,b=[c[...,k] for k in range(3)]; m=((r-b>24)&(r>=g-2)&(g>.5*r)&(r<215)&(q[...,3]>150)&(X_<245)&(Y_>225)&(Y_<335)).astype(np.uint8); n,l,st,ce=cv2.connectedComponentsWithStats(cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)),connectivity=8); z=np.zeros(m.shape,np.float32)
    for j in range(1,n):
        k=(l==j)&(m>0)
        if 25<st[j,4]<520 and st[j,2]<34 and st[j,3]<26 and (r-b)[k].mean()>33: z[cv2.dilate((l==j).astype(np.uint8),np.ones((3,3),np.uint8))>0]=1
    if not z.any(): return q
    L=(c@np.float32((.3,.55,.15))); new=np.dstack([np.clip(L*2.25,0,232),L*.28,L*.26]); w=z*np.clip((r-b-8)/14,0,1); w=cv2.GaussianBlur(w,(0,0),.5)[...,None]; return np.dstack([(c*(1-w)+new*w)*a,q[...,3]]).astype(np.float32)
def rest(p,v):
    if v==4: return back60.make(p,4)
    O,n,M,R=pieces(p,v); q=compose(p,v,O,n,M,R)
    if v==3: q=[red_button(z) for z in q]
    return q
def whole(q):
    "no crumbs beside him: whatever hangs on nothing is gone"
    a=(q[...,3]>16).astype(np.uint8); n,l,st,_=cv2.connectedComponentsWithStats(a,connectivity=8)
    if n<3: return q
    m=1+int(np.argmax(st[1:,4])); k=np.zeros(a.shape,np.uint8)
    for j in range(1,n):
        if j!=m and st[j,4]<420: k|=(l==j).astype(np.uint8)
    if not k.any(): return q
    q=q.copy(); q[(cv2.dilate(k,np.ones((3,3),np.uint8))>0)&(l!=m)]=0; return q
def boxed(q,t,d=0):
    "from the canvas into the box of this film, straight colours; what is not there is grey as in the others"
    x=300+d+t['x0']; y=620+t['y0']; z=straight(q); o=np.zeros((t['h'],t['w'],4),np.uint8); y1,x1=min(H,y+t['h']),min(W,x+t['w']); o[:y1-y,:x1-x]=z[y:y1,x:x1]; return o
def pack_film(D):
    out=[]
    for s_ in range(0,len(D),12): out.append(pack_(np.stack(D[s_:s_+12])))
    return out
def one(a):
    p,v=a; t0=time.time(); t=s.find(p,0,v)[0]; d=side_step(p,v); D=[]; lost=0
    if v!=4: O,n,M,R=pieces(p,v)
    for a0 in range(0,t['n'],24):
        pick=list(range(a0,min(t['n'],a0+24))); q=back60.make(p,4,pick) if v==4 else compose(p,v,O,n,M,R,pick)
        if v==3: q=[red_button(z) for z in q]
        for z in q: z=whole(z); D.append(boxed(z,t,d)); lost=max(lost,float((z[...,3]>40).sum()-(D[-1][...,3]>40).sum()))
        if a0==0: np.save('/dev/shm/t/first_%d_%d.npy'%(p,v),q[0])
    if v!=4: del O
    b=pack_film(D); pickle.dump(b,open(W_+'blocks_%d.pkl'%t['id'],'wb')); return p,v,t['id'],len(D),sum(len(x) for g in b for x in g),int(t['off'][-1]-t['off'][0]),'lost outside the box',lost,'%d s'%(time.time()-t0)
if __name__=='__main__':
    for x in sys.argv[1:]: print(*one(tuple(map(int,x.split('/')))),flush=True)
