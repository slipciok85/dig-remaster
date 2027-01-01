"""the four turtles that were put together wrongly (costumes 109-112), out of the paintings of the two others (108, 113) and with the light of these: python3 turtles.py [sheet.jpg] -> turtles.pkl"""
import sys; sys.path[:0]=["/home/claude/work/rodent","/home/claude/work/beasts"]; av=sys.argv[1:]; sys.argv=['x','202']
from dump import safe
import fram,bpose,numpy as np,cv2,struct,zlib,pickle,beastdata as data
from cos import palettes
from scipy import ndimage as nd
R=safe('/home/claude/work/rodent/rm_full'); P=palettes(32)[-1].astype(np.float32); d,cls,A,POSES,plain=bpose.read(); B=data.Beasts(); G=5; X0,Y0,W,H=44,126,72,56 # the frame that all of them are laid into
KNOWN={(p['c'],p['key']):p for p in POSES}
def key32(c,px,on,x,y):
    m=0xffffffff; k=2166136261^c
    for v in (on.shape[1],on.shape[0],x+999,y+999): k=((k*16777619)&m)^v
    for v,o in zip(px.ravel().tolist(),on.ravel().tolist()): k=((k^(v if o else 0))*16777619)&m
    return k
def raw(c,i):
    an,x,y,px,on=R[c][i]; o=np.zeros((H,W,4),np.float32); h,w=on.shape; q=o[y-Y0:y-Y0+h,x-X0:x-X0+w]; q[...,:3]=P[px]*(on[...,None]>0); q[...,3]=255*(on>0); return o
def painted(c,i):
    "the painting of a picture, laid into the frame: premultiplied"
    an,x,y,px,on=R[c][i]; p=KNOWN[c,key32(c,px,on,x,y)]; o=np.zeros((H*G,W*G,4),np.float32)
    for a,ax,ay,s,fl,cut in p['parts']:
        q=B.art(a).astype(np.float32); u,v=int(round((ax-X0)*G)),int(round((ay-Y0)*G)); t=o[v:v+q.shape[0],u:u+q.shape[1]]; q=q[:t.shape[0],:t.shape[1]]; t[:]=q+t*(1-q[...,3:]/255.)
    return o
up=lambda m,b=1.4: cv2.GaussianBlur(np.kron(m.astype(np.float32),np.ones((G,G),np.float32)),(0,0),b)
def over(a,b): return a+b*(1-a[...,3:]/255.)
def move(a,dx,dy): return cv2.warpAffine(a,np.float32([[1,0,dx*G],[0,1,dy*G]]),(a.shape[1],a.shape[0]),flags=cv2.INTER_LINEAR)
def quilt(target,sources,r=1.1,soft=1.2):
    "out of several paintings: of each spot the one whose picture is most like the target there. sources: (raw, painting)"
    def cost(a,b):
        c=np.abs(a[...,:3]-b[...,:3]).sum(-1)/3*((a[...,3]>0)&(b[...,3]>0)); c=np.where((a[...,3]>0)!=(b[...,3]>0),90.,c); return cv2.GaussianBlur(c.astype(np.float32),(0,0),r)
    C=np.stack([cost(target,a) for a,_ in sources]); k=C.argmin(0); w=np.stack([up(k==i,G*.45*soft) for i in range(len(sources))]); w/=w.sum(0,keepdims=True)+1e-6; o=sum(w[i][...,None]*sources[i][1] for i in range(len(sources))); return o,k
def show(L,f,cols=4,raws=()):
    T=[]
    for t,a in L:
        if a.shape[0]==H: a=np.kron(a,np.ones((G,G,1),np.float32)); a=a.copy(); a[...,:3]*=(a[...,3:]>0)
        r=(a[...,:3]+np.float32((90,60,92))*(1-a[...,3:]/255.)).clip(0,255).astype(np.uint8)[...,::-1].copy(); cv2.putText(r,t,(3,12),0,.45,(0,255,255),1); T.append(np.pad(r,((0,3),(0,3),(0,0))))
    while len(T)%cols: T.append(np.zeros_like(T[0]))
    cv2.imwrite(f,np.vstack([np.hstack(T[i:i+cols]) for i in range(0,len(T),cols)]),[1,92])
def shifted(c,i,dx=0,dy=0):
    a,b=raw(c,i),painted(c,i)
    if dx or dy: a=np.roll(np.roll(a,dy,0),dx,1); b=move(b,dx,dy)
    return a,b
def low(a): return cv2.resize(a,(W,H),interpolation=cv2.INTER_AREA)
def tint(o,t,s=1.2,lo=.62,hi=1.7):
    "the light and the colours of the picture, softly"
    q=low(o); m=((t[...,3]>0)&(q[...,3]>90)).astype(np.float32); g=lambda x:cv2.GaussianBlur(x.astype(np.float32),(0,0),s); w_=g(m)+1e-3; c=g(q[...,:3]*m[...,None]*255/np.maximum(q[...,3:],60))/w_[...,None]; d_=g(t[...,:3]*m[...,None])/w_[...,None]; k=np.where(w_[...,None]>.04,(d_+6)/(c+6),1.).clip(lo,hi); k=cv2.resize(k.astype(np.float32),(W*G,H*G),interpolation=cv2.INTER_CUBIC); o=o.copy(); o[...,:3]=np.minimum(o[...,:3]*k,o[...,3:]); return o
def tidy(o,t):
    "nothing where the picture has nothing near"
    near=nd.binary_dilation(t[...,3]>0,np.ones((3,3))); return o*np.minimum(1,up(near,G*.35)*1.05)[...,None]
SH=[(dx,dy) for dx in (-1,0,1) for dy in (-1,0,1)]
def like(t,among,most=10,shifts=((0,0),)):
    "the pictures that are most like this one, moved a little: [(raw, painting)]"
    L=[]
    for c,i in among:
        a=raw(c,i)
        for dx,dy in shifts:
            q=np.roll(np.roll(a,dy,0),dx,1) if dx or dy else a; L.append((np.abs(q-t).sum(),c,i,dx,dy))
    L.sort(); return [shifted(c,i,dx,dy) for _,c,i,dx,dy in L[:most]]
def build():
    S=[(113,2),(113,45),(113,101),(113,113),(108,47),(113,147),(113,56)]; still=[shifted(c,i,dx,dy) for c,i in S for dx,dy in SH]+[shifted(108,0,dx,dy) for dx,dy in SH]+[shifted(108,i) for i in (43,44,45,46)]
    O={}; t=raw(109,49); fin,_=quilt(t,still,1.7); fin=tidy(tint(fin,t),t); final=(t,fin); melt=[(113,i) for i in range(113,len(R[113]))]; MV=[(dx,dy) for dx in range(-6,7,2) for dy in (-2,-1,0,1,2)]; sl={}
    for c in (109,110,111,112):
        t=raw(c,2); base=(t,tidy(tint(quilt(t,still)[0],t),t)); was=None
        for n in range(len(R[c])):
            t=raw(c,n); same=next((k for k in O if k[1]==n and np.abs(raw(*k)-t).max()<1),None)
            if same: O[c,n]=O[same]; was=(t,O[c,n]); continue # the four of them end in the same way
            if n>=54: src=[final,(raw(113,2),painted(113,2))]+[shifted(113,2,-1,0)]+([was] if was else [])+like(t,melt,12,MV)
            else: src=[base,final]+[(raw(q,m),painted(q,m)) for q in (108,113) for m in range(max(0,n-1),min(len(R[q]),n+2)) if n<45 or q==108]
            exact=[b_ for a_,b_ in src[2:] if np.abs(a_-t).max()<1]
            if exact: O[c,n]=exact[0]
            else: o,_=quilt(t,src); O[c,n]=tidy(tint(o,t,1.,.7,1.5),t)
            was=(t,O[c,n])
    return O
if __name__=='__main__':
    O=build(); pickle.dump(O,open('/tmp/turtles.o.pkl','wb')); L=[]
    for c in (109,110,111,112):
        for n in ((56,60,62,64,66,68,72,76,78,80,84,86,88,90,92) if c==109 else ()): L+=[('%d.%d'%(c,n),raw(c,n)),('',O[c,n])]
    show(L,av[0] if av else '/tmp/turtles.jpg',6)
    arts=[]; poses=[]; seen={}
    def put(o):
        q=o.clip(0,255).round().astype(np.uint8); ys,xs=np.nonzero(q[...,3]>2); a0,b0,a1,b1=xs.min(),ys.min(),xs.max()+1,ys.max()+1; q=q[b0:b1,a0:a1]; k=q.tobytes()
        if k not in seen: z=zlib.compress(np.diff(q.transpose(2,0,1),axis=2,prepend=0).astype(np.uint8).tobytes(),9); seen[k]=len(arts); arts.append(struct.pack('<4I',q.shape[1],q.shape[0],1,len(z))+z)
        return seen[k],X0+a0/G,Y0+b0/G,q.shape[1]/G
    for (c,n),o in sorted(O.items()):
        an,x,y,px,on=R[c][n]; a,ax,ay,w_=put(o); on=on>0
        for flip in (0,1):
            p,q=(px[:,::-1],on[:,::-1]) if flip else (px,on); x_=1-x-on.shape[1] if flip else x; ax_=1-ax-w_ if flip else ax
            poses.append((c,on.shape[1],on.shape[0],x_,y,G,[(a,ax_,ay,flip)],key32(c,p,q,x_,y)))
    pickle.dump(dict(arts=arts,poses=poses,plain={c:np.asarray(plain[113],np.uint8).tobytes() for c in (109,110,111,112)}),open('/home/claude/work/rodent/turtles.pkl','wb')); print(len(arts),'paintings %.2f MB'%(sum(map(len,arts))/1e6),len(poses),'pictures')
