# The modern handheld computer of the HD style. python3 make.py -> tablet.pkl (pictures for icons/pack.py) and 328..331.bin (portraits for plus/pack.py)
import cv2,numpy as np,struct,zlib,pickle,os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
H=1080; W=1920; SX0,SY0,SX1,SY1=560,56,1256,975   # where the screen of the tablet lies in a picture of 1920x1080
def quant(a,n):   # few colours, as on a cel: packs well and stays clean
    q=a.reshape(-1,3).astype(np.float32); s=q[np.random.default_rng(1).choice(len(q),60000)]
    _,_,c=cv2.kmeans(s,n,None,(3,24,.5),1,cv2.KMEANS_PP_CENTERS); c=np.clip(np.round(c),0,255).astype(np.uint8); out=np.zeros(len(q),np.int32)
    for i in range(0,len(q),100000): out[i:i+100000]=((q[i:i+100000,None]-c[None].astype(np.float32))**2).sum(2).argmin(1)
    return c[out].reshape(a.shape)
T={}
for k,f in((1310,'glove'),(1311,'hand')):
    b=cv2.imread(f+'_x4.png'); q=np.float32([[371.5,44],[823.5,31.5],[847.5,646.5],[378.5,654.5]])*4
    M=cv2.getPerspectiveTransform(q,np.float32([[SX0,SY0],[SX1,SY0],[SX1,SY1],[SX0,SY1]])); a=cv2.warpPerspective(cv2.GaussianBlur(b,(0,0),1.1),M,(W,H),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE)
    a=cv2.addWeighted(a,1.35,cv2.GaussianBlur(a,(0,0),1.2),-.35,0); a[SY0-3:SY1+4,SX0-3:SX1+7]=(9,8,7)
    dark=cv2.morphologyEx((a.max(2)>22).astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); ys,xs=np.where(dark); x0=max(0,xs.min()-4); print(f,'uses',x0,xs.max(),ys.min(),ys.max())
    a[a.max(2)<12]=0; a=quant(a,200)
    # the dark around the hand is no part of it, but the line of ink around it is
    n,l=cv2.connectedComponents((a.max(2)<20).astype(np.uint8),connectivity=4); own=np.ones(a.shape[:2],np.uint8)
    for c in {l[0,0],l[0,-1],l[-1,0],l[H-1,900],l[2,960]}-{0}: own[l==c]=0
    own=cv2.morphologyEx(own,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); own[SY0:SY1,SX0:SX1]=1
    # two layers: the tablet as if nobody held it, and the hand, which moves a little in front of it
    A=a.astype(np.float32); clean=A.copy(); held=np.zeros((H,W),np.uint8)
    for x0,x1,y0,y1 in ((505,SX0-3,250,815),(SX1+7,1312,170,905)):       # beside the screen: from the last free line above to the first one below
        g=A[:,x0:x1].max(2); rim=lambda y:(np.arange(x1-x0)*np.clip(g[y]-45,0,None)).sum()/max(1,np.clip(g[y]-45,0,None).sum())
        def line(ys):
            r=np.median([rim(y) for y in ys]); return r,np.median([cv2.warpAffine(A[y:y+1,x0:x1],np.float32([[1,0,r-rim(y)],[0,1,0]]),(x1-x0,1),borderMode=cv2.BORDER_REPLICATE)[0] for y in ys],0)
        r0,l0=line(range(y0-24,y0)); r1,l1=line(range(y1,y1+24)); 
        for y in range(y0,y1):
            t=(y-y0)/(y1-y0); r=r0+(r1-r0)*t; m=lambda l,c:cv2.warpAffine(l[None].astype(np.float32),np.float32([[1,0,r-c],[0,1,0]]),(x1-x0,1),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[0]
            clean[y,x0:x1]=m(l0,r0)*(1-t)+m(l1,r1)*t
        d=np.abs(A[:,x0:x1]-clean[:,x0:x1]).max(2)>26; d[:y0]=0; d[y1:]=0; held[:,x0:x1]=cv2.morphologyEx(cv2.morphologyEx(d.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8)),cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)); print(f,'rim',x0+r0,x0+r1)
    tab=np.zeros((H,W),np.uint8); q=np.array([[519,17],[1291,17],[1289,1010],[514,1010]])
    rl=lambda y:519+(514-519)*(y-17)/993.; rr=lambda y:1291+(1289-1291)*(y-17)/993.
    ys=np.arange(H)[:,None]; xs=np.arange(W)[None]; tab=((xs>=rl(ys)-3)&(xs<=rr(ys)+3)&(ys>=14)&(ys<=1014)).astype(np.uint8)&own
    e=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)); hand=(own&(1-tab))|held; n,l,st,_=cv2.connectedComponentsWithStats(hand); hand=np.isin(l,[i for i in range(1,n) if st[i,4]>900]).astype(np.uint8)
    # what of the hand is hidden behind the edge of the tablet goes on a little, so that no gap opens there
    big=cv2.dilate(hand,e); al=cv2.GaussianBlur(big*255.,(0,0),.8)/255; layer=np.where(big[...,None]>0,A,0); T[k]=np.dstack([(layer*al[...,None]+.5).astype(np.uint8)[...,::-1],(al*255+.5).astype(np.uint8)])[:,430:]
    al=cv2.GaussianBlur(cv2.dilate(tab,e)*255.,(0,0),.8)/255; T[1318]=np.dstack([(np.where(tab[...,None]>0,clean,0)*al[...,None]+.5).astype(np.uint8)[...,::-1],(al*255+.5).astype(np.uint8)])[:,490:1320]
    T[k+6]=np.repeat(T[k][:,-6:-5],4,1)  # how the arm goes on beyond 16:9
g=np.uint8([90,110,60]); over=lambda t,b:t[...,:3]+b*(1-t[...,3:]/255.)
def show(k,dx):
    b=np.zeros((H,1490,3))+g[::-1]; b[:,60:890]=over(T[1318],b[:,60:890]); h=np.roll(T[k],dx,1); return over(h,b).astype(np.uint8)[...,::-1]
cv2.imwrite('/tmp/sp/tart.jpg',np.vstack([np.hstack([show(k,0),show(k,-9)]) for k in(1310,1311)]))
def rnd(n,r):
    m=np.zeros((n*4,n*4),np.uint8); r*=4; N=n*4; cv2.rectangle(m,(r,0),(N-r,N),255,-1); cv2.rectangle(m,(0,r),(N,N-r),255,-1)
    for x in(r,N-r):
        for y in(r,N-r): cv2.circle(m,(x,y),r,255,-1)
    return cv2.resize(m,(n,n),interpolation=cv2.INTER_AREA)
ap=cv2.imread('apps.png'); h=512
cells=[ap[4:h-5,4:h-5],ap[4:h-5,h+4:-4],ap[h+4:-4,4:h-5],ap[h+4:-4,h+4:-4]]
for k,(c,n) in enumerate(((0,232),(1,232),(2,128))):
    a=quant(cv2.resize(cells[c],(n,n),interpolation=cv2.INTER_AREA),96); m=rnd(n,n*22//100).astype(np.float32)/255
    T[1312+k]=np.dstack([(a[...,::-1]*m[...,None]+.5).astype(np.uint8),(m*255+.5).astype(np.uint8)])
w=cells[3]; w=cv2.resize(w,(512,512),interpolation=cv2.INTER_CUBIC)[:, 62:450]; a=quant(w,128); T[1315]=np.dstack([a[...,::-1],np.full(a.shape[:2],255,np.uint8)])
pickle.dump(T,open('tablet.pkl','wb'))
S=[cv2.imread(f+'.png') for f in('faces','half','open','blink','oo','ee')]; N=432; sheet=[]
for p in range(4):
    x,y=p%2*512,p//2*512; C=[cv2.resize(s[y+4:y+508,x+4:x+508],(N,N),interpolation=cv2.INTER_AREA) for s in S]; base=quant(C[0],160)
    # mouth and eyes: only where the sheets really differ, softly
    def region(d,y0,y1):
        g=cv2.GaussianBlur(np.abs(d.astype(int)-C[0]).max(2).astype(np.float32),(0,0),2.5); g[:int(y0*N)]=0; g[int(y1*N):]=0; g[:,:int(.25*N)]=0; g[:,int(.75*N):]=0
        n,l,st,_=cv2.connectedComponentsWithStats((g>12).astype(np.uint8)); keep=[i for i in range(1,n) if st[i,4]>120]; m=np.isin(l,keep).astype(np.uint8); return m
    out=[base]; info=[]
    for i,(y0,y1) in((1,(.44,.78)),(2,(.44,.80)),(3,(.24,.46)),(4,(.44,.80)),(5,(.44,.80))):
        m=cv2.dilate(region(C[i],y0,y1),np.ones((7,7),np.uint8)); s=cv2.GaussianBlur(m.astype(np.float32),(0,0),2.2)[...,None]; q=quant(C[i],160); o=(base*(1-s)+q*s+.5).astype(np.uint8); o[s[...,0]<.01]=base[s[...,0]<.01]; out.append(o)
        ys,xs=np.where(s[...,0]>=.01); info.append((xs.min(),ys.min(),xs.max()+1,ys.max()+1))
    e=info[2]; d=[np.diff(base[...,::-1].astype(np.int16),axis=1,prepend=0)&255]+[(o[...,::-1].astype(np.int16)-base[...,::-1])&255 for o in out[1:]]
    z=zlib.compress(b''.join(v.astype(np.uint8).tobytes() for v in d),9); open(f'{328+p}.bin','wb').write(struct.pack('<7HI',N,N,6,*e,len(z))+z); print(p,info,len(z)); sheet.append(np.hstack(out))
cv2.imwrite('/tmp/sp/tfaces.jpg',np.vstack(sheet))
