# Checks every picture that the game shows (written by the test version with rm_frames=1), not single cels:
# two heads on one neck, an old face beside or under the new one, no new head at all.
from export import *
IL=pickle.load(open('ex.pkl','rb'))[0]
def read(fn='/tmp/frames.bin'):
    d=open(fn,'rb').read(); o=0
    while o<len(d):
        mg,c,l,t,w,h,n,bad,nc=struct.unpack_from('<9i',d,o); assert mg==0x4D415246; o+=36; H_=[]; L_=[struct.unpack_from('<4i',d,o+16*i) for i in range(nc)]; o+=16*nc
        for i in range(n): H_.append(struct.unpack_from('<4i',d,o)+(struct.unpack_from('<15I',d,o+16),)); o+=76
        px=np.frombuffer(d,np.uint8,w*h,o).reshape(h,w); o+=w*h; on=np.frombuffer(d,np.uint8,w*h,o).reshape(h,w)>0; o+=w*h
        yield c,l,t,px,on,H_,bad,L_
def al_(i): return cv2.resize(IL[i][0][...,3].astype(np.float32),(BW,BH),interpolation=cv2.INTER_AREA)
AC={}
HAS={(e[0],e[1],e[4]+q) for e in pickle.load(open('ex.pkl','rb'))[1] for q in range(4)}
def alpha(i):
    if i not in AC: AC[i]=al_(i)
    return AC[i]
def person(i): w=IL[i][3]; return w if isinstance(w,str) else w[0]
def paint(f,cx,cy,rw=46,rh=50,z=4):
    'around a head, with the fine heads'
    c,l,t,px,on,H_,bad,L_=f; B=np.zeros((rh,rw),np.uint8); O=np.zeros((rh,rw),bool); x0,y0=cx-rw//2,cy-12
    for y in range(rh):
        for x in range(rw):
            u,v=x+x0-l,y+y0-t
            if 0<=u<px.shape[1] and 0<=v<px.shape[0] and on[v,u]: B[y,x]=px[v,u]; O[y,x]=True
    im=np.where(O[...,None],P[15][B],[95,95,115]).astype(np.float32); big=cv2.resize(im,(rw*z,rh*z),interpolation=cv2.INTER_NEAREST); old=big.copy()
    for pic,sx,sy,st,th in H_:
        art=IL[pic][0]; art=art if st>0 else art[:,::-1]; lo=np.asarray(IL[pic][1]).reshape(BH,BW); lo=lo if st>0 else lo[:,::-1]
        left=(sx if st>0 else sx-BW+1)-x0; top=sy-y0; there=np.array([[(th[j]>>k)&1 for k in range(BW)] for j in range(BH)],bool); there=there if st>0 else there[:,::-1]
        hidden=((lo>0)&(lo<255)&~there).astype(np.float32); show=1-cv2.resize(hidden,(BW*4,BH*4),interpolation=cv2.INTER_LINEAR)
        X,Y=left*z,top*z
        for y in range(BH*4):
            for x in range(BW*4):
                if 0<=Y+y<rh*z and 0<=X+x<rw*z and art[y,x,3]>2: q=show[y,x]; big[Y+y,X+x]=big[Y+y,X+x]*(1-art[y,x,3]/255*q)+art[y,x,:3]*q
    return big.clip(0,255).astype(np.uint8)
def check(f):
    c,l,t,px,on,H_,bad,L_=f; out=[]; h,w=px.shape; cover=np.zeros((h,w),bool); near=np.zeros((h,w),bool)
    for a in range(len(H_)):
        pic,sx,sy,st,th=H_[a]; A=alpha(pic); A=A if st>0 else A[:,::-1]; left=(sx if st>0 else sx-BW+1)-l; top=sy-t
        lo=np.asarray(IL[pic][1]).reshape(BH,BW); lo=lo if st>0 else lo[:,::-1]; chin=np.where(((lo>0)&(lo<255)).any(1))[0].max()
        for y in range(BH):
            for x in range(BW):
                if 0<=top+y<h and 0<=left+x<w:
                    if A[y,x]>110: cover[top+y,left+x]=True
        y0,y1,x0,x1=max(0,top-2),max(0,min(h,top+chin+4)),max(0,left),max(0,min(w,left+BW)); near[y0:y1,x0:x1]=True
        for b in range(a):
            if person(H_[b][0])==person(pic) and abs(H_[b][1]-sx)<16 and abs(H_[b][2]-sy)<14: out.append(('two',sx,sy,99))
    if H_:
        who=person(H_[0][0]); hair,skin,ex=WHO[who]; rest=on&~cover&near
        face=rest&(np.isin(px,list(hair))|np.isin(px,[205,204]))
        dark=rest&np.isin(px,[208,209,192,193]); m=(face|dark).sum()
        if m>=5: out.append(('left',H_[0][1],H_[0][2],int(m)))
    # a face that is a piece of its own lies over the new head
    for pic,sx,sy,st,th in H_:
        who=person(pic); hair,skin,ex=WHO[who]; keys=[n_ for n_,(cel,x,y,s_) in enumerate(L_) if (c,cel,pic) in HAS]
        if not keys: continue
        A=alpha(pic); m=0
        for cel,x,y,s_ in L_[keys[-1]+1:]:
            if (c,cel) not in C: continue
            a=g(c,cel); X=500+s_*x; Y=340+y
            for v in range(a.shape[0]):
                if not sy<=Y+v<sy+BH: continue
                for u in range(a.shape[1]):
                    k=(X+s_*u-sx)*st
                    if 0<=k<BW and a[v,u] and A[Y+v-sy,k]>150 and Y+v-sy<11 and (a[v,u] in skin or a[v,u] in hair or a[v,u] in (193,194,208,209)): m+=1
        if m>=8: out.append(('over',sx,sy,m))
    # the old face is still in the picture where the new one should be; or he looks the other way
    O=None
    for pic,sx,sy,st,th in H_:
        if IL[pic][3]!='mag' and not isinstance(IL[pic][3],str): continue
        if c in SUIT: continue
        who=person(pic); hair,skin,ex=WHO[who]; lo=np.asarray(IL[pic][1]).reshape(BH,BW); A=alpha(pic); m=0
        for v in range(BH):
            for u in range(BW):
                if 0<lo[v,u]<255 and not th[v]>>u&1 and A[v,u]>150:
                    X,Y=sx+st*u-l,sy+v-t
                    if 0<=X<w and 0<=Y<h and on[Y,X] and (px[Y,X] in skin or px[Y,X] in hair or px[Y,X] in (193,194,208,209)): m+=1
        if m>=7: out.append(('under',sx,sy,m))
        if O is None: O=whole(f)
        P_=np.zeros((BH,BW),np.uint8)
        for v in range(BH):
            for u in range(BW):
                X,Y=sx+st*u,sy+v
                if 0<=X<1040 and 0<=Y<640: P_[v,u]=O[Y,X]
        def side(q,top=12):
            ha=np.where(np.isin(q[2:9],list(hair)))[1]; sk=np.where(np.isin(q[3:11],list(skin)))[1]
            return 0 if len(ha)<8 or len(sk)<6 else sk.mean()-ha.mean()
        a,b=side(P_),side(np.where(lo==255,0,lo))
        if a*b<0 and abs(a)>1.1 and abs(b)>1.1: out.append(('turned',sx,sy,int(abs(a)*10)))
    # old heads with nothing new on them
    for who,(hair,skin,ex) in WHO.items():
        if who=='old' and c not in (215,216,217,220,223,224,225,213,222): continue
        if who=='brink' and c in (215,223): continue
        hm=(np.isin(px,list(hair))&on&~cover).astype(np.uint8); n,lb,s_,_=cv2.connectedComponentsWithStats(hm,connectivity=8)
        for k in range(1,n):
            x,y,ww,hh,ar=s_[k]
            if ar<16 or ww>18 or hh>16 or ww<5: continue
            sk=(np.isin(px[y:y+12,max(0,x-3):x+ww+3],list(skin))&on[y:y+12,max(0,x-3):x+ww+3]&~cover[y:y+12,max(0,x-3):x+ww+3]).sum()
            if sk>=12: out.append(('none '+who,l+x+ww//2-9,t+y-1,int(ar)))
    return out
def original(f,cx,cy,rw=46,rh=50,z=4):
    'the same picture as it was in 1995'
    c,l,t,px,on,H_,bad,L_=f; B=np.zeros((rh,rw),np.uint8); x0,y0=cx-rw//2,cy-12
    for cel,x,y,st in L_:
        if (c,cel) not in C: continue
        a=g(c,cel); a=a if st>0 else a[:,::-1]; H,W=a.shape; X=500+(x if st>0 else -x-W+1)-x0; Y=340+y-y0
        for v in range(max(0,-Y),min(H,rh-Y)):
            for u in range(max(0,-X),min(W,rw-X)):
                if a[v,u]: B[Y+v,X+u]=a[v,u]
    return cv2.resize(np.where((B>0)[...,None],P[15][B],[95,95,115]).astype(np.uint8),(rw*z,rh*z),interpolation=cv2.INTER_NEAREST)
def whole(f):
    c,l,t,px,on,H_,bad,L_=f; B=np.zeros((640,1040),np.uint8)
    for cel,x,y,st in L_:
        if (c,cel) not in C: continue
        a=g(c,cel); a=a if st>0 else a[:,::-1]; H,W=a.shape; X=500+(x if st>0 else -x-W+1); Y=340+y
        if X<0 or Y<0 or X+W>1040 or Y+H>640: continue
        q=B[Y:Y+H,X:X+W]; q[a>0]=a[a>0]
    return B
if __name__=='__main__':
    from collections import Counter,defaultdict
    fr=list(read()); print(len(fr),'pictures'); bad=defaultdict(list); K=Counter()
    for i,f in enumerate(fr):
        for q in check(f): bad[(q[0],f[0])].append((q[3],i,q)); K[q[0]]+=1
    print(K); [print(k,len(v)) for k,v in sorted(bad.items())]
    pickle.dump(dict(bad),open('/tmp/framesbad.pkl','wb'))
    want=sys.argv[1] if len(sys.argv)>1 else ''; T=[]
    for k,v in sorted(bad.items()):
        if want and not k[0].startswith(want): continue
        v=sorted(v,reverse=True); per=int(sys.argv[2]) if len(sys.argv)>2 else 3
        for j in np.unique(np.linspace(0,len(v)-1,per).astype(int)): 
            _,i,q=v[j]; im=np.vstack([original(fr[i],q[1]+9,q[2]+2),paint(fr[i],q[1]+9,q[2]+2)])[:].copy(); cv2.putText(im,f'{k[1]} {k[0]} {q[3]} {len(v)}',(2,10),0,.35,(255,255,0),1); T.append(im)
    N=13; T=T[:N*3]; T+=[np.zeros_like(T[0])]*(-len(T)%N); cv2.imwrite('/tmp/sp/fr.png',np.vstack([np.hstack(T[i:i+N]) for i in range(0,len(T),N)])[...,::-1])
