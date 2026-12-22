# Works out what is beside the narrow rooms. The result only says from which spot of the room each new spot is taken.
# A code is y * 1024 + x of the room, or -1 - a colour of its palette, or LIVE. python paint.py [room ...]
import ctypes,sys,glob,re,struct,zlib,pickle,os,numpy as np,cv2,try2
from rooms import load
L=ctypes.CDLL('./pm.so'); F=ctypes.POINTER(ctypes.c_float); U=ctypes.POINTER(ctypes.c_int); B=64; IN=2; LIVE=-1000; ROUND=-100000; SEEN=set()  # rooms whose picture is drawn over by objects: taken from what is seen
class Pal:
    def __init__(s,pal,pic): s.pal,s.pic=pal,pic
    def __getitem__(s,c):
        c=np.asarray(c); c=np.where(c<=ROUND,ROUND-c,c); w=s.pic.shape[1]; return s.pal[np.where(c>=0,s.pic.ravel()[np.maximum(c>>10,0)*w+(c&1023)*(c>=0)],np.clip(-1-c,0,255))]
def rooms():
    "id -> (Pal, codes)"
    D={}
    for f in glob.glob('/home/claude/work/wide/dump/*.raw'):
        k=int(os.path.basename(f).split('_')[0]); d=open(f,'rb').read(); w,h=struct.unpack('<2i',d[:8]); pic=np.frombuffer(d[784:],np.uint8).reshape(h,w)
        if '_live' in f: SEEN.add(k)
        D[k]=(Pal(np.frombuffer(d[16:784],np.uint8).reshape(256,3),pic),(np.arange(h)[:,None]*1024+np.arange(w)[None]).astype(np.int32))
    return D
def pm(im,guess,n,it,K,band,seed,lam=6000,idx=None,ctx=None):
    t=np.ascontiguousarray(np.concatenate([im[:,-K:] if ctx is None else ctx,guess],1).astype(np.float32)); s=np.ascontiguousarray(im.astype(np.float32)); o=np.zeros((im.shape[0],n),np.int32)
    si=np.ascontiguousarray(idx) if idx is not None else None
    L.fill(t.ctypes.data_as(F),t.shape[1],t.shape[0],K,K+n,s.ctypes.data_as(F),s.shape[1],it,ctypes.c_float(lam),band,seed,si.ctypes.data_as(U) if idx is not None else None,o.ctypes.data_as(U) if idx is not None else None)
    return o if idx is not None else t[:,K:].clip(0,255)
def half(pal,ix,seed=1,guess=None,noise=1):
    "right side of a picture"
    ix=ix[:,:-IN]; im=pal[ix]; h=im.shape[0]; rg=np.random.default_rng(seed)
    g=(try2.side(im,B,1,96) if guess is None else guess).astype(np.float32)
    for q,n,it in((4,14,6),(2,8,6)):
        sm=cv2.resize(im,(im.shape[1]//q,h//q),interpolation=cv2.INTER_AREA); gs=cv2.resize(g,(B//q,h//q),interpolation=cv2.INTER_AREA)
        lo=cv2.resize(pm(sm,gs+rg.normal(0,n*noise,gs.shape),B//q,it,24//q,max(5,30//q),seed),(B,h),interpolation=cv2.INTER_CUBIC); g=lo if q==2 else .35*g+.65*lo
    return pm(im,g,B,6,24,26,seed,idx=ix)
def near(pal,rgb,ix):
    "palette numbers of the room closest to these colours"
    use=np.unique(pal.pic); d=((rgb.reshape(-1,1,3).astype(np.float32)-pal.pal[use][None])**2).sum(-1); return -1-use[d.argmin(1)].reshape(rgb.shape[:2]).astype(np.int32)
def clone(pal,ix,src,ref,tx=1.0,reach=40):
    "right side out of a piece of the room (h x B numbers), fitted in tone to the edge; ref: columns beside the edge"
    a=pal[src].astype(np.float32); e=cv2.GaussianBlur(pal[ref].astype(np.float32).mean(1,keepdims=True),(1,41),0)-cv2.GaussianBlur(a[:,:8].mean(1,keepdims=True),(1,41),0)
    return near(pal,(a+e*np.exp(-np.arange(B)/reach)[None,:,None]).clip(0,255),ix)
def local(pal,ix,rgb,reach=130,easy=2.5):
    "colours by number: first of all those that the room uses nearby at this height, so that changes of its light stay together"
    h,n=rgb.shape[:2]; pic=pal[ix]*0; num=np.where(ix>=0,pal.pic.ravel()[np.maximum(ix>>10,0)*pal.pic.shape[1]+(ix&1023)*(ix>=0)],0); b=np.array([[0,8,2,10],[12,4,14,6],[3,11,1,9],[15,7,13,5]])/16-.47
    out=np.zeros((h,n),np.int32); allc=np.unique(pal.pic)
    v=rgb.astype(np.float32)+np.tile(b,(h//4+1,n//4+1))[:h,:n,None].astype(np.float32)*np.clip(rgb.mean(-1,keepdims=True)*.05,1,6)
    for y in range(0,h,4):
        c=np.bincount(num[max(0,y-28):y+32,-reach:].ravel(),minlength=256); use=np.flatnonzero(c>=4); q=v[y:y+4].reshape(-1,1,3)
        d1=((q-pal.pal[use][None])**2).sum(-1); d2=((q-pal.pal[allc][None])**2).sum(-1); t=np.where(d1.min(1)<=d2.min(1)*easy+90,use[d1.argmin(1)],allc[d2.argmin(1)]); out[y:y+4]=t.reshape(-1,n)
    return -1-out
def align(edge,y,R=9,fade=26):
    "shift the painted rows near the join up or down so that every line of the room meets its own continuation"
    h=y.shape[0]; e=edge.astype(np.float32); f=y.astype(np.float32); D=np.arange(-R,R+1)
    # the room's last columns, continued along their own slant, against the first painted ones
    m=e[:,-2:].mean(1); g=f[:,:2].mean(1); m=m-cv2.blur(m[:,None],(1,61))[:,0]; g=g-cv2.blur(g[:,None],(1,61))[:,0]
    C=np.zeros((h,len(D)),np.float32)
    for i,d in enumerate(D):
        q=np.abs(m-g[np.clip(np.arange(h)+d,0,h-1)]).sum(1); C[:,i]=cv2.blur(q[:,None],(1,5))[:,0]+.35*abs(d)
    S=6.*np.abs(D[:,None]-D[None]).astype(np.float32); A=C.copy(); B_=np.zeros_like(C,int)
    for t in range(1,h):
        q=A[t-1][None]+S; B_[t]=q.argmin(1); A[t]+=q.min(1)
    p_=np.zeros(h,int); p_[-1]=A[-1].argmin()
    for t in range(h-1,0,-1): p_[t-1]=B_[t][p_[t]]
    d=cv2.GaussianBlur(D[p_].astype(np.float32)[:,None],(1,9),0)[:,0]; n=y.shape[1]; w=np.exp(-(np.arange(n)/fade)**2)
    X=np.tile(np.arange(n,dtype=np.float32),(h,1)); Y=np.arange(h,dtype=np.float32)[:,None]+d[:,None]*w[None]
    return cv2.remap(f,X,Y.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def join(pal,ix,y,reach=30):
    "lines first, then the tone: a broad part that fades slowly and a fine one right at the join"
    e0=pal[ix[:,-6-IN:-IN]].astype(np.float32); y=align(e0,y); n=np.arange(y.shape[1])
    d=cv2.GaussianBlur((e0.mean(1)-y[:,:6].mean(1))[:,None],(1,31),0); y=y+np.clip(d,-28,28)*np.exp(-n/reach)[None,:,None]
    d=cv2.GaussianBlur((e0[:,-2:].mean(1)-y[:,:2].mean(1))[:,None],(1,5),0); y=y+np.clip(d,-60,60)*np.exp(-n/5.)[None,:,None]
    return y.clip(0,255)
def seam(pal,ix,codes):
    "how much stronger the step at the join is than between other columns nearby"
    v=np.concatenate([pal[ix[:,-14-IN:-IN]],pal[codes[:,:14]]],1).astype(np.float32); v=cv2.blur(v,(1,3)); g=np.abs(np.diff(v,axis=1)).mean((0,2)); return float(g[13]/(np.median(np.r_[g[4:12],g[15:23]])+1.2)),float(g[13])
def picture(pal,ix,l,r): return pal[np.concatenate([l[:,:B-IN],l[:,B-IN:],ix[:,IN:-IN],r[:,:IN],r[:,IN:]],1)]
if __name__=='__main__':
    import fix
    D=rooms(); want=[int(x) for x in sys.argv[1:]] or [k for k in sorted(D) if not os.path.exists('maps.pkl') or k not in pickle.load(open('maps.pkl','rb'))]; C=pickle.load(open('maps.pkl','rb')) if os.path.exists('maps.pkl') else {}
    for k in want:
        pal,ix=D[k]; f=ix[:,::-1].copy(); l=fix.left(k,pal,f); r=fix.right(k,pal,ix); C[k]=(ix.shape[1],np.ascontiguousarray(l[:,::-1]),r); print(k,flush=True); pickle.dump(C,open('maps.pkl','wb'))
    out=[]
    for k,(w,l,r) in sorted(C.items()):
        c=np.concatenate([l,r],1); h=c.shape[0]; dy=(c>>10)-np.arange(h)[:,None]; ok=c>=0; assert abs(dy[ok]).max(initial=0)<128
        rd=c<=ROUND; c=np.where(rd,ROUND-c,c); dy=(c>>10)-np.arange(h)[:,None]; ok=c>=0
        P=np.stack([np.where(ok,c&255,np.where(c==LIVE,0,-1-c)),np.where(ok,((c>>8)&1)+6*rd,np.where(c==LIVE,4,2)),np.where(ok,dy+128,128)]).astype(np.int16)
        z=zlib.compress(np.diff(P,axis=2,prepend=0).astype(np.uint8).tobytes(),9); out.append(struct.pack('<iiii',k,w,h|(k in SEEN)<<16,len(z))+z)
    open('/home/claude/src/scummvm/dists/engine-data/sides.dat','wb').write(b'DRS3'+struct.pack('<ii',len(out),B)+b''.join(out)); print(len(out),sum(map(len,out))//1024,'KB')
