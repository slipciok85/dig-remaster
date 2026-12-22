# Rooms that need a hand of their own; all others are painted by the general way. Pictures are always seen as "right side".
import numpy as np,cv2,paint as p
def dither(pal,rgb,ix):
    b=np.array([[0,8,2,10],[12,4,14,6],[3,11,1,9],[15,7,13,5]])/16-.47; h,w=rgb.shape[:2]
    return p.near(pal,(rgb+np.tile(b,(h//4+1,w//4+1))[:h,:w,None]*7).clip(0,255),ix)
def glass(pal,fx):
    "room 52: the pane mirrors the sky on the other side, so more of that sky belongs into it"
    ix=fx[:,::-1]; im=pal[ix].astype(np.float32); h,w=ix.shape; B=p.B; X=np.arange(-B,0); Y=np.arange(h)
    im=im[:,p.IN:]                                                  # the frame is dropped
    pane=im[:,:26].copy()
    base=np.stack([np.interp(Y,[0,20,40,60,90,120,150,178,199],[np.median(pane[max(0,y-9):y+10,:14,c]) for y in(4,20,40,60,90,120,150,176,196)]) for c in range(3)],1)
    base=np.repeat(base[:,None],B,1)
    lum=lambda a:a@np.array([.3,.5,.2],np.float32)
    def wisp(y0,y1,x0,flat):                                        # clouds of the real sky, mirrored
        a=im[y0:y1,x0:x0+B]; a=a[:,::-1]; q=lum(a); return np.clip((q-flat)/(248-flat),0,1)
    A=np.zeros((h,B),np.float32)
    def put(a,y,k):
        n=a.shape[0]; e=np.minimum(1,np.minimum(np.arange(n),n-1-np.arange(n))/6)[:,None]; A[y:y+n]=np.maximum(A[y:y+n],(a*e*k)[:h-y])
    put(cv2.resize(wisp(0,24,232,160),(B,46)),0,.95); put(wisp(30,72,140,170),48,.42); put(wisp(74,98,136,190),92,.55)
    # follow the slope of everything in the pane
    M=np.float32([[1,0,0],[-.23,1,0]]); A=cv2.warpAffine(A,np.float32([[1,0,0],[-.23,1,.23*B]]),(B,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    light=np.array([206,196,190],np.float32); g=base+(light-base)*A[...,None]*.62
    # low clouds: the pane has more of them further right
    yy,xx=np.mgrid[0:h,-B:0].astype(np.float32); c=cv2.remap(im,xx+B+4,np.clip(yy-15,0,h-1),cv2.INTER_LINEAR); m=np.clip((yy+.23*xx*0-146)/16,0,1)[...,None]; g=g*(1-m)+c*m
    # the sea under the mirrored sky
    line=190-.231*xx; m=np.clip((yy-line)/1.5+.5,0,1)[...,None]; sea=np.array(np.median(im[192:199,2:20].reshape(-1,3),0)); g=g*(1-m)+sea*m
    # hand over from the last columns of the room
    d=im[:,:3].mean(1)-g[:,-3:].mean(1)
    for x in range(B):
        t=B-1-x; s=cv2.GaussianBlur(d.reshape(h,1,3),(1,2*(t//2)+1),0).reshape(h,3) if t>1 else d
        s=np.stack([np.interp(Y-.23*t,Y,s[:,c]) for c in range(3)],1); g[:,x]+=s*np.exp(-t/15)
    return dither(pal,g[:,::-1],ix)
def sheet(pal,ix,res,reg,use,seed=1,band=5,rows=None,flip=False,it=8):
    """Water, sky and sand: columns of the region reg (y0,y1[,x1]) of the result are put together again from the open places use
    [(x0,x1,y0,y1)] of the room. ix is seen as right side; use is given as in the room, so it is turned round for a left side."""
    h,w=ix.shape; rg=np.random.default_rng(seed); ok=np.zeros((h,w),bool)
    for a,b,c,d in use: ok[c:d,(w-b if flip else a):(w-a if flip else b)]=1
    g=pal[res].astype(np.float32).copy(); y0,y1=reg[:2]; x1=reg[2] if len(reg)>2 else p.B
    for y in range(y0,y1):
        q=min(h-1,max(0,y if rows is None else int(rows(y))))
        for e in range(1,40):
            v=np.concatenate([ix[t][ok[t]] for t in range(max(0,q-e),min(h,q+e+1))])
            if len(v)>=14: break
        g[y,:x1]=pal[rg.choice(v,x1)]
    src=pal[ix].astype(np.float32); src[~ok]=4000.
    o=p.pm(src,g,p.B,it,24,band,seed,2500,idx=ix,ctx=pal[ix[:,:-p.IN]][:,-24:]); r=res.copy(); r[y0:y1,:x1]=o[y0:y1,:x1]; return r
def mirror(pal,ix,axis,y1=None):
    "the other half of something round: columns turned round at axis"
    h,w=ix.shape; x=np.clip(2*axis-(w-p.IN+np.arange(p.B)),0,w-1); a=pal[ix[:,x]].astype(np.float32); e=pal[ix[:,-6-p.IN:-p.IN]].astype(np.float32).mean(1)-a[:,:6].mean(1); e=cv2.GaussianBlur(e.reshape(h,1,3),(1,7),0)
    k=np.clip((a.mean(-1,keepdims=True)-30)/50,0,1); return dither(pal,a+e*k*np.exp(-(np.arange(p.B)/45)**2)[None,:,None],ix)
def ledge(ix,r,y0,y1,n):
    "stone that runs on: its last n columns forth and back again, with a ragged edge above and below"
    w=ix.shape[1]-p.IN; i=np.arange(p.B); j=i%(2*n); x=w-1-np.where(j<n,j,2*n-1-j); r=r.copy(); rg=np.random.default_rng(5); e=cv2.GaussianBlur(rg.normal(0,1,(1,p.B)).astype(np.float32),(9,1),0)[0]*5
    for c in range(p.B):
        t=min(1,c/12); a=int(y0+e[c]*t); b=int(min(ix.shape[0],y1+e[::-1][c]*t)) if y1<ix.shape[0] else y1; r[a:b,c]=ix[a:b,x[c]]
    return r
SEED={}
# how far into the room colours may be taken from, and how easily others may be used
NEAR={35:(30,99),51:(30,99),59:(30,99),69:(30,99),76:(30,99),84:(40,99),'84r':(16,99),43:(60,99),79:(60,99),64:(50,99),82:(60,99),109:(60,99),5:(60,99)}
PICK=dict(l.split() for l in open('pick.txt') if l.strip() and l[0]!='#')
def painted(k,s,pal,ix):
    q=PICK.get(f'{k}{s}'); y=cv2.imread(f'gen/{k}{s}_{q}.png')[:,:,::-1]; return p.local(pal,ix,p.join(pal,ix,y),*NEAR.get(f'{k}{s}',NEAR.get(k,(130,2.5))))
def left(k,pal,ix):
    if PICK.get(f'{k}l','old')!='old': return painted(k,'l',pal,ix)
    if k==52: r=p.half(pal,ix); r[30:]=glass(pal,ix[30:]); return r
    if k==106: return np.full((ix.shape[0],p.B),ix[100,-6],np.int32)
    s,n=SEED.get((k,'l'),(1,1)); r=p.half(pal,ix,seed=s,noise=n)
    if k==38: r=ledge(ix,r,127,200,60)
    if k==32: r=ledge(ix,r,146,183,22)
    if k==77: r=sheet(pal,ix,r,(0,200),[(2,15,0,200),(66,96,138,200),(60,100,0,75)],flip=True)
    if k==85: r=sheet(pal,ix,r,(0,200),[(2,14,0,200),(0,320,0,5)],flip=True,band=110,rows=lambda y:y+(y*37)%90-45)
    if k==70:                                                       # the sea glitters, as beside the tower
        rg=np.random.default_rng(4); sea=pal[r].astype(int); sea=sea[...,0]>sea[...,2]-25
        for y in range(70,118):
            v=ix[max(y-1,74):max(y,75)+1,-9:-p.IN].ravel(); on=np.flatnonzero(sea[y]&(rg.random(p.B)<min(1,(y-68)/8))); r[y,on]=rg.choice(v,len(on))
    return r
def right(k,pal,ix):
    if PICK.get(f'{k}r','old')!='old': return painted(k,'r',pal,ix)
    if k==106: return np.full((ix.shape[0],p.B),ix[100,-6],np.int32)
    if k==101: return np.full((ix.shape[0],p.B),p.LIVE,np.int32)         # an animated sea lies here: the game mirrors it while it moves
    if k==78: h,w=ix.shape; x=np.clip(479-(w-p.IN+np.arange(p.B)),0,w-1); return p.ROUND-ix[:,x]
    s,n=SEED.get((k,'r'),(1,1)); r=p.half(pal,ix,seed=s,noise=n)
    if k==38: r=ledge(ix,r,94,200,40)
    if k==77: r=sheet(pal,ix,r,(0,200),[(294,316,0,200)])
    if k==85: r=sheet(pal,ix,r,(0,200),[(306,317,0,200),(0,320,0,5)],band=110,rows=lambda y:y+(y*37)%90-45)
    if k==32: r=sheet(pal,ix,r,(56,200),[(304,316,56,83),(284,291,56,83),(294,316,84,200)])
    if k==91: r=sheet(pal,ix,r,(88,122),[(230,316,88,114)])
    if k==52: r=sheet(pal,ix,r,(151,230),[(170,350,151,177),(312,350,177,186)],band=64,rows=lambda y:y if y<168 else 168+(y*5)%9)
    return r
