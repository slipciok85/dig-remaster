"""two films in which he works with a bone and with a shovel -> the same with our own jaw bone and a whole shovel, each man in a wider column
python3 tool.py bone | shovel: eleven/act_low_back19.mp4 -> eleven/act_low_bone19.mp4, eleven/act_low_back20.mp4 -> eleven/act_low_tool20.mp4"""
import sys; sys.path[:0]=['/home/claude/work/drawn']
import key,cv2,numpy as np,subprocess
from scipy.ndimage import distance_transform_edt as edt,gaussian_filter1d as gf
D='/home/claude/work/drawn/'; WIDE,UP=736,64; GREEN=np.array((0,171,60),np.uint8)
def chan(a): return [a[...,k].astype(int) for k in range(3)]
def ivory(a): r,g,b=chan(a); return (r>185)&(g>r*.77)&(b>r*.55)
def skin(a): r,g,b=chan(a); return (r>150)&(g>r*.48)&(g<r*.72)&(b>45)&(b<g+8)
def green(a): r,g,b=chan(a); return (g-np.maximum(r,b)>45)
def ink(a): return a.max(-1)<105
def parts(m,least):
    n,l,s,c=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8); return [(l==k,s[k,4],c[k]) for k in range(1,n) if s[k,4]>=least]
def bone(a):
    "where the bone is and how he holds it: the fist at its end, the other one, and the way from the first to the second and on"
    m=ivory(a); P=parts(m,240)
    if not P: return None
    M=np.zeros_like(m)
    for q,_,_ in parts(m,20):
        M|=q
    big=max(P,key=lambda q:q[1]); X=np.stack(np.nonzero(M)[::-1],1).astype(float)
    return M,P
def shaft(P):
    "the horn, the piece between the fists, and the knob at the end"
    horn=max(P,key=lambda q:q[1]); rest=[q for q in P if q is not horn]
    if not rest: return horn,None,[]
    near=sorted(rest,key=lambda q:np.hypot(*(q[2]-horn[2]))); return horn,near[0],near[1:]
# ---- the jaw bone: along u from its hinge (0) to the front teeth (1), v to the side of the teeth, both in parts of its length
EDGE=[(-.02,-.01),(.0,-.055),(.10,-.075),(.30,-.062),(.55,-.066),(.80,-.050),(.955,-.004),(1.,.045),(.975,.062),(.90,.052),(.75,.042),(.60,.040),(.42,.046),(.30,.060),(.225,.095),(.190,.150),(.185,.205),(.150,.235),(.105,.215),(.110,.165),(.085,.120),(.030,.075)]
TEETH=[(.60,.050,.036),(.655,.052,.040),(.710,.053,.046),(.765,.053,.050),(.820,.050,.054),(.875,.050,.060),(.940,.060,.092)] # where, how wide, how high
BONE,LIGHT,SHADE,LINE=[np.float32(q) for q in ((232,214,176),(249,240,214),(196,168,124),(34,22,16))]
def smooth(P,k=8):
    P=np.array(P,float); n=len(P); o=[]
    for i in range(n):
        a,b,c,d=P[i-1],P[i],P[(i+1)%n],P[(i+2)%n]
        for s in range(k): t=s/k; o.append(.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t*t*t))
    return np.array(o)
def jaw(shape,p,d,L,side=1,first=-1.):
    "premultiplied: r g b a. p: its hinge, d: the way to the front teeth. first: nothing of it is drawn before that"
    S=4; h,w=shape; n=np.array([-d[1],d[0]])*side; at=lambda Q:np.round((np.array(p)+np.outer(np.array(Q)[:,0]*L,d)+np.outer(np.array(Q)[:,1]*L,n))*S*16).astype(np.int32)
    def fill(Q): m=np.zeros((h*S,w*S),np.uint8); cv2.fillPoly(m,[at(Q)],255,cv2.LINE_AA,4); return m.astype(np.float32)/255
    small=lambda m:cv2.resize(m,(w,h),interpolation=cv2.INTER_AREA)
    y,x=np.mgrid[:h*S:S*2,:w*S:S*2].astype(np.float32)/S; body=fill(smooth(EDGE)); tooth=np.zeros_like(body); T=[]
    for u,b,t in TEETH:
        q=[(u-b*.5,.028),(u-b*.44,.052),(u-b*.10,.05+t*.92),(u+b*.10,.05+t),(u+b*.36,.054),(u+b*.46,.028)]; m=fill(smooth(q,6)); T.append(m); tooth=np.maximum(tooth,m)
    k=max(3,int(round(1.35*S))); K=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k+1,2*k+1)); K2=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k+2,k+2)); every=np.maximum(body,tooth); out=cv2.dilate(every,K); rows=np.zeros((h*S,w*S,3),np.float32)+LINE
    yy,xx=np.mgrid[:h*S,:w*S].astype(np.float32)/S; v=((xx-p[0])*n[0]+(yy-p[1])*n[1])/L; u=((xx-p[0])*d[0]+(yy-p[1])*d[1])/L; del xx,yy
    lit=n[1]<0 # which of its sides looks up
    e=cv2.erode(body,K2); wave=.008*np.sin(u*31)+.005*np.sin(u*73+1); c=np.where((((v+.018+wave)<0) if lit else ((v-.012+wave)>0))[...,None],SHADE,BONE); hi=((v-.022-wave*.6)>0) if lit else ((v+.036+wave*.6)<0); c=np.where(hi[...,None]&((u>.02)&(u<.97))[...,None],LIGHT,c); rows=rows*(1-e[...,None])+c*e[...,None]
    for (tu,b,t),m in zip(TEETH,T): z=cv2.erode(m,K2); c=np.where((u>tu+b*.12)[...,None],SHADE*.35+BONE*.65,LIGHT); up=(v>.036).astype(np.float32); rows=rows*(1-z[...,None]*up[...,None])+c*(z*up)[...,None]
    if first>-1: out=out*(u>first)
    a=small(out); return np.dstack([small(rows*out[...,None]),a*255])
# ---- the film with the bone
LONG=246; TIP=62; EDGE_=586 # the bone; how far its narrow end goes on beyond his fist
def grip(a,man):
    "the fist at the hinge, the one farther up (or none), the way of the bone"
    m=ivory(a); P=[]
    for q,s,c in parts(m,240):
        xs=np.nonzero(q)[1]
        if (xs.max()<620 and (xs.min()<500 or xs.min()<480) and not xs.min()>=560) if man==0 else (xs.min()>=560 and xs.max()<1110): P.append((q,s,c))
    if not P: return None
    horn=max(P,key=lambda q:q[1]); rest=sorted([q for q in P if q is not horn],key=lambda q:np.hypot(*(q[2]-horn[2]))); return horn,rest
def axis(q,toward):
    X=np.stack(np.nonzero(q)[::-1],1).astype(float); c=X.mean(0); v,V=np.linalg.eigh(np.cov((X-c).T)); d=V[:,1]; d=d if d@(np.array(toward)-c)>0 else -d; u=(X-c)@d; return c,d,u.min(),u.max()
def holds(F,man,lo,hi):
    n=len(F); T=np.full((n,6),np.nan) # fist, second fist, way
    for i in range(lo,hi):
        g=grip(F[i],man)
        if g is None: continue
        horn,rest=g; rest=[q for q in rest if q[1]>300]; mid=next((q for q in rest if (1250 if man==0 else 780)<q[1]<1800),None) if len(rest)>1 else None
        if mid is not None:
            c,d,u0,u1=axis(mid[0],horn[2])
            if u1-u0>40: T[i]=(*(c+d*(u0-17)),*(c+d*(u1+17)),*d); continue
        # both fists together at the end of the bone
        X=np.stack(np.nonzero(horn[0])[::-1],1).astype(float); knob=rest[0][2] if rest else None; body=np.array([200.+512*man,300.]); s=X[np.argmin(np.hypot(*(X-(knob if knob is not None else body)).T))]; near=X[np.hypot(*(X-s).T)<95]; c=near.mean(0); d=np.linalg.eigh(np.cov((near-c).T))[1][:,1]; d=d if d@(X.mean(0)-s)>0 else -d; e=c+d*((near-c)@d).min(); T[i]=(*(e-d*20),np.nan,np.nan,*d)
    if man==0: # the blow itself
        T[61]=T[60]
        for i in (62,63): T[i]=(493,187,np.nan,np.nan,-.30,-.954)
        for i in (64,65): T[i]=(409,497,np.nan,np.nan,.997,.07)
    return T
def clean(a):
    "without the bone: what is behind it is green, or goes on from beside it"
    m=ivory(a); M=np.zeros_like(m)
    for q,_,_ in parts(m,20): M|=q
    if not M.any(): return a,M
    S=skin(a); S=np.isin(cv2.connectedComponents(S.astype(np.uint8))[1],[k for k,s in enumerate(cv2.connectedComponentsWithStats(S.astype(np.uint8))[2]) if k and s[4]>60]); el=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)); hand=cv2.dilate(S.astype(np.uint8),el(4))>0; D_=cv2.dilate(M.astype(np.uint8),el(7))>0; r,g,b=chan(a); pale=(r>150)&(g>r*.70)&(b>r*.5)
    cloth=((b>r+12)&(r<70)&(g<60)&(b>38))|((r>120)&(g<r*.55)&(b<70)&(r-g>60)); R=M|(D_&pale&~S)|(D_&~S&~cloth&~green(a)&~(hand&ink(a)))|(D_&~S&~cloth&(g>r+6)&~green(a)); keep=~R&~(cv2.dilate(R.astype(np.uint8),el(1))>0)&~(ink(a)&D_)
    gr=green(a); dg,ig=edt(~(keep&gr),return_indices=True); db,ib=edt(~(keep&~gr),return_indices=True); q=np.where((dg<db+26)[...,None],a[ig[0],ig[1]],a[ib[0],ib[1]]); o=a.copy(); o[R]=q[R]; f=cv2.medianBlur(o,5); o[R]=f[R]; return o,R
def person(a,x,width=512):
    "one man in the middle of a wider column, nothing of his neighbours"
    h,w=a.shape[:2]; fg=~green(a); n,l,s,c=cv2.connectedComponentsWithStats(fg.astype(np.uint8),connectivity=8); k=max(range(1,n),key=lambda k:s[k,4]*(x<=c[k][0]<x+width)); m=l==k
    for j in range(1,n):
        if j!=k and x<=c[j][0]<x+width and s[j,4]>30 and x<=s[j,0]: m|=l==j
    m=cv2.dilate(m.astype(np.uint8),np.ones((3,3),np.uint8))>0; o=np.zeros((h+UP,WIDE,3),np.uint8)+GREEN; pad=(WIDE-width)//2; x0,x1=max(0,x-pad),min(w,x+width+pad); v=o[UP:,x0-x+pad:x1-x+pad]; q=m[:,x0:x1]; v[q]=a[:,x0:x1][q]; return o
def fists(a,at,r=36):
    "the hands that lie over it"
    S=skin(a); S=cv2.morphologyEx(S.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))>0; el=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)); k=S|((cv2.dilate(S.astype(np.uint8),el)>0)&ink(a)); y,x=np.mgrid[:a.shape[0],:a.shape[1]]; o=np.zeros(S.shape,bool)
    for p in at:
        if not np.isnan(p[0]): o|=np.hypot(x-p[0],y-p[1])<r
    return k&o
def write(name,frames):
    h,w=frames[0].shape[:2]; p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','%dx%d'%(w,h),'-r','24','-i','-','-c:v','libx264rgb','-qp','0','-preset','veryfast',D+'eleven/%s.mp4'%name],stdin=subprocess.PIPE)
    for f in frames: p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close(); p.wait()
def calm(T,s=1.):
    "less trembling, but each part of the movement for itself"
    o=T.copy()
    for k in range(T.shape[1]):
        ok=~np.isnan(T[:,k]); e=np.flatnonzero(np.diff(np.r_[0,ok.astype(int),0]))
        for a,b in zip(e[::2],e[1::2]):
            if b-a>4: o[a:b,k]=gf(T[a:b,k],s,mode='nearest')
    n=np.hypot(o[:,4],o[:,5]); o[:,4]/=n; o[:,5]/=n; return o
def nearjaw(shape,p,d,L,side=1,first=-1.):
    n=np.array([-d[1],d[0]]); P=np.array([p+d*u*L+n*v*L for u in (-.06,1.05) for v in (-.28,.28)]); x0,y0=np.floor(P.min(0)-6).astype(int); x1,y1=np.ceil(P.max(0)+7).astype(int); s=jaw((y1-y0,x1-x0),np.array(p)-(x0,y0),d,L,side,first); o=np.zeros(shape+(4,),np.float32); a,b,c,e=max(0,x0),max(0,y0),min(shape[1],x1),min(shape[0],y1); o[b:e,a:c]=s[b-y0:e-y0,a-x0:c-x0]; return o
def bones(F):
    A=holds(F,0,19,79); A=np.vstack([calm(A[:62]),A[62:64],calm(A[64:])]); B=calm(holds(F,1,19,92)); out=[]
    for i,a in enumerate(F):
        c,_=clean(a); row=[]
        for j,T in enumerate((A,B,None)):
            p=person(c,512*j)
            if T is not None and not np.isnan(T[i,4]):
                pad=(WIDE-512)//2; off=np.array([pad-512*j,UP]); f=T[i,:2]+off; r=T[i,2:4]+off; d=T[i,4:]; both=not np.isnan(r[0]); back=.20*LONG; b=nearjaw(p.shape[:2],f+d*(LONG-TIP),-d,LONG,1) if both else nearjaw(p.shape[:2],f-d*back,d,LONG,1,.20-14/LONG); # the narrow end with the front teeth is what he works with, as in the game
                if both and j==1 and 19<=i<92: b=b*np.clip(EDGE_-np.mgrid[:p.shape[0],:p.shape[1]][1].astype(np.float32)+.5,0,1)[...,None] # it goes behind the edge of the door
                q=p.astype(np.float32)*(1-b[...,3:]/255)+b[...,:3]; k=fists(p,[f]+([r] if both else [f+d*16]),40 if both else 46); q[k]=p[k]; p=q.clip(0,255).astype(np.uint8)
            row.append(p)
        out.append(np.hstack(row))
    return out

# ---- the film with the shovel: its point goes out of the picture for a moment, but it is as stiff as ever
def shovels(F):
    n,h,w=F.shape[:3]; X=1024; ref=F[24][:,X:]; box=(1240-X-20,1536-X); grey=lambda a:(a.max(-1).astype(int)-a.min(-1)<26)&(a.max(-1)<112)&~green(a); q=cv2.connectedComponentsWithStats(cv2.morphologyEx(grey(ref).astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5),np.uint8)),connectivity=8); k=max((k for k in range(1,q[0]) if q[2][k,1]<120),key=lambda k:q[2][k,4]); x0,y0,bw,bh=q[2][k,:4]; x0-=8; bw+=16; y1=y0+bh+6; y0=max(0,y0-8); T=np.pad(ref,((UP,0),(0,0),(0,0)),mode='constant'); T[:UP]=GREEN; tpl=T[UP+y0-6:UP+y1,x0:x0+bw]; half=int(len(tpl)*.52); out=[]
    print('blade',x0,y0,bw,y1-y0)
    for i,a in enumerate(F):
        row=[person(a,512*j) for j in range(3)]; p=row[2]; pad=(WIDE-512)//2; m=~green(a[:,X:]); top=[xx for xx in range(180,512) if m[0,xx]]
        if len(top)>5 and i not in (12,13):
            z=p[UP-40:UP+260,pad+180:pad+512]; r=cv2.matchTemplate(z,tpl[half:],cv2.TM_SQDIFF_NORMED); v,_,(mx,my),_=cv2.minMaxLoc(r); X0=pad+180+mx; Y0=UP-40+my-half; g=~green(tpl); g=cv2.dilate(g.astype(np.uint8),np.ones((3,3),np.uint8))>0; rows=np.arange(len(tpl))+Y0<UP+14; g&=rows[:,None]; dst=p[max(0,Y0):Y0+len(tpl),X0:X0+bw]; c=max(0,-Y0); dst[g[c:]]=tpl[c:][g[c:]]
            if i%2==0: print(i,'%.3f'%v,X0,Y0)
        out.append(np.hstack(row))
    return out
# ---- the shovel that he levers with: in the film it is a plain magenta rod. Along u from the point of the blade (0) to the end of the grip (1)
STEEL=[np.float32(q) for q in ((78,76,90),(112,112,128),(46,44,56))]; WOOD=[np.float32(q) for q in ((140,74,36),(178,102,54),(92,46,22))]; INK_=np.float32((16,13,18))
BLADE=[(.0,.0),(.035,.032),(.09,.066),(.15,.084),(.215,.092),(.262,.090),(.285,.074),(.290,.044),(.300,.024),(.300,-.024),(.290,-.044),(.285,-.074),(.262,-.090),(.215,-.092),(.15,-.084),(.09,-.066),(.035,-.032)]
def shovel(shape,p,d,L,end=None):
    "premultiplied. p: the point of the blade, d: the way to the grip. end: what lies before that spot of the way is stuck in the wall"
    S=4; h,w=shape; n=np.array([-d[1],d[0]]); at=lambda Q:np.round((np.array(p)+np.outer(np.array(Q)[:,0]*L,d)+np.outer(np.array(Q)[:,1]*L,n))*S*16).astype(np.int32)
    def fill(Q): m=np.zeros((h*S,w*S),np.uint8); cv2.fillPoly(m,[at(Q)],255,cv2.LINE_AA,4); return m.astype(np.float32)/255
    band=lambda a,b,q,r:[(a,q),(b,r),(b,-r),(a,-q)]; K=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)); k=int(round(1.4*S)); small=lambda m:cv2.resize(m,(w,h),interpolation=cv2.INTER_AREA)
    y,x=np.mgrid[:h*S,:w*S].astype(np.float32)/S; u=((x-p[0])*d[0]+(y-p[1])*d[1])/L; v=((x-p[0])*n[0]+(y-p[1])*n[1])/L; up=v if n[1]<0 else -v; del x,y
    C=np.zeros((h*S,w*S,3),np.float32)+INK_; A=np.zeros((h*S,w*S),np.float32)
    def part(m,c):
        nonlocal C,A
        o=cv2.dilate(m,K(k)); i=cv2.erode(m,K(max(1,k//2))); C=C*(1-o[...,None])+INK_*o[...,None]; C=C*(1-i[...,None])+c*i[...,None]; A=np.maximum(A,o)
    tone=lambda M,t:np.where((up>t)[...,None],M[1],np.where((up<-t)[...,None],M[2],M[0]))
    ring=np.maximum(fill([(.865,.013),(.955,.060),(1.,.060),(1.,-.060),(.955,-.060),(.865,-.013)])-fill([(.893,.0),(.958,.042),(.970,.042),(.970,-.042),(.958,-.042)]),0)
    part(ring,tone(STEEL,.030)); part(fill(band(.972,1.012,.052,.052)),np.where((u>.995)[...,None],WOOD[2],WOOD[0])) # the grip
    part(fill(band(.36,.875,.0185,.0185)),tone(WOOD,.0065)); b=fill(smooth(BLADE,6)); part(b,np.where((np.abs(v)<.016)[...,None],STEEL[2],tone(STEEL,.045))); part(fill(band(.17,.40,.006,.0235)),tone(STEEL,.008))
    if end is not None: A=A*(u*L>end)
    return np.dstack([small(C*A[...,None]),small(A)*255])
SHOVELLONG,ROD=372,462; CRACK=400 # how long the shovel and the rod of the film are; where the edge of the door is that he pushes the blade behind
def levers(F):
    import pole; n,h,w=F.shape[:3]; out=[]; pad=(WIDE-512)//2; T=np.full((n,4),np.nan); Q=[]
    for i,a in enumerate(F):
        o,l=pole.without(a[:,:512]); m=pole.magenta(a[:,:512]); vis=None
        if l is not None:
            c,d=np.array(l[:2]),np.array(l[2:4]); e0,e1=c+d*l[4],c+d*l[5]; low,top,q=(e1,e0,-d) if e1[1]>e0[1] else (e0,e1,d)
            if not (low[0]<8 or low[0]>504) and np.hypot(*(top-low))<ROD-24 and top[1]>6 and 6<top[0]<506: low=top-q*ROD # its lower end is behind his legs
            T[i]=(*low,*q); y,x=np.mgrid[:h,:512].astype(np.float32); vis=(m,x,y,l[6])
        n_,l_,s_,_=cv2.connectedComponentsWithStats((~green(o)).astype(np.uint8),connectivity=8); o=o.copy(); o[np.isin(l_,[k for k in range(1,n_) if s_[k,4]<400])]=GREEN # specks
        Q.append((o,vis))
    S=calm2(T)
    for i,a in enumerate(F):
        if i%2: out.append(out[-1]); continue # each drawing is held for two pictures
        o,vis=Q[i]; full=np.zeros_like(a)+GREEN; full[:,:512]=o; p=person(full,0)
        if vis is not None:
            m,x,y,r=vis; low,q=S[i,:2],S[i,2:]; u=(x-low[0])*q[0]+(y-low[1])*q[1]; v=-(x-low[0])*q[1]+(y-low[1])*q[0]; core=np.abs(v)<r*.55; k=np.clip(u.astype(int),0,ROD+40); N=np.bincount(k[core],minlength=ROD+41)+1e-3; seen=np.bincount(k[core],weights=m[core].astype(float),minlength=ROD+41)/N>.45; seen=cv2.morphologyEx(seen.astype(np.uint8)[:,None],cv2.MORPH_CLOSE,np.ones((21,1),np.uint8))[:,0]>0; b_=int(.30*SHOVELLONG); seen[:b_]=seen[:b_].mean()>.62; front=np.zeros((h+UP,WIDE),bool); front[UP:,pad:pad+512]=seen[k]&(np.abs(v)<46)&(u>-9)&(u<ROD+30); front[:UP]|=True; front[:,:pad]=True; front[:,pad+512:]=True
            s=near(p.shape[:2],low+np.array([pad,UP]),q,SHOVELLONG); X=np.mgrid[:h+UP,:WIDE][1].astype(np.float32)-pad; edge={14:1e4,15:1e4,16:440,17:440,18:405,19:405,98:392,99:392,100:470,101:470}.get(i,CRACK if 20<=i<98 else 1e4); s=s*np.clip(edge-X+.5,0,1)[...,None]
            free=green(p)|front; soft=cv2.GaussianBlur(free.astype(np.float32),(0,0),.7); al=s[...,3:]/255*soft[...,None]; p=(p.astype(np.float32)*(1-al)+s[...,:3]*soft[...,None]).clip(0,255).astype(np.uint8)
        full2=np.zeros_like(a)+GREEN; full2[:,1024:]=pole.without(a[:,1024:])[0]; out.append(np.hstack([p,person(a,512),person(full2,1024)]))
    return out
def near(shape,p,d,L):
    "the same as shovel, but only the part of the picture where it is has to be painted"
    n=np.array([-d[1],d[0]]); P=np.array([p+d*u*L+n*v*L for u in (-.02,1.04) for v in (-.11,.11)]); x0,y0=np.floor(P.min(0)-6).astype(int); x1,y1=np.ceil(P.max(0)+7).astype(int); s=shovel((y1-y0,x1-x0),np.array(p)-(x0,y0),d,L); o=np.zeros(shape+(4,),np.float32); a,b,c,e=max(0,x0),max(0,y0),min(shape[1],x1),min(shape[0],y1); o[b:e,a:c]=s[b-y0:e-y0,a-x0:c-x0]; return o
def calm2(T):
    "the two drawings of a pair are one; a breath of smoothing while it is stuck in the wall"
    o=T.copy(); ok=~np.isnan(T[:,0]); a,b=20,98; o[a:b]=gf(T[a:b],1.,axis=0,mode='nearest'); n=np.hypot(o[:,2],o[:,3]); o[:,2:]/=n[:,None]; return o
# ---- Brink's hand is stuck in a crack: what is in there is not seen. Where it goes in the edge is torn, as the crack is
def torn(a,on,at,along):
    "of what is marked in on all goes that lies to the left of (along 0: x = at) or above (1: y = at) the edge. A line of ink stays where it goes in"
    h,w=on.shape; t=np.arange(h if along==0 else w,dtype=float); e=at+2.*np.sin(t*.19)+1.2*np.sin(t*.47+.6); y,x=np.mgrid[:h,:w]; d=x-e[:,None] if along==0 else y-e[None]; o=a.astype(np.float32); me=on&(~green(a)|(cv2.dilate((~green(a)).astype(np.uint8),np.ones((5,5),np.uint8))>0)); body=cv2.erode((~green(a)).astype(np.uint8),np.ones((3,3),np.uint8))>0
    ink=np.clip(3.6-d,0,1)*(on&body); o=o*(1-ink[...,None])+np.float32((15,13,18))*ink[...,None]; out=(np.clip(.5-d,0,1)*me)[...,None]; o=o*(1-out)+GREEN.astype(np.float32)*out; return o.clip(0,255).astype(np.uint8)
def stuck8(F):
    "seen from the front: the line of the crack above and below the sleeve goes. Seen from behind: the hand is in the crack"
    out=[]
    for i,a in enumerate(F):
        a=a.copy(); m=~green(a)
        if i>=16:
            c=m[:,294]; t=b=200
            while t>100 and c[t-1]: t-=1
            while b<300 and c[b+1]: b+=1
            z=a[110:262,295:332]; r,g,b_=chan(z); cloth=(b_>r+4)&(r>60)&(g<150); cloth=cv2.morphologyEx(cloth.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0; k=np.arange(110,262); z[((k<t-1)|(k>b+1))[:,None]&~cloth]=GREEN
        if i>=23:
            r,g,b_=chan(a[:200,600:800]); hair=(r>150)&(r<222)&(g>105)&(g<165)&(b_<95)&(r-g<78); hair=cv2.morphologyEx(hair.astype(np.uint8),cv2.MORPH_OPEN,np.ones((9,9),np.uint8))>0; el=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*n+1,2*n+1)); tone=((r>105)&(r<235)&(r-g>24)&(r-g<82)&(b_<g*.74))|hair; tone=cv2.morphologyEx(tone.astype(np.uint8),cv2.MORPH_OPEN,el(1)); n_,l_=cv2.connectedComponents(tone,connectivity=4); u=np.unique(l_[hair&(tone>0)]); hair=np.isin(l_,u[u>0]); hair=cv2.morphologyEx(hair.astype(np.uint8),cv2.MORPH_CLOSE,el(5))>0; pad_=np.pad(hair.astype(np.uint8),40); more=(cv2.morphologyEx(pad_,cv2.MORPH_CLOSE,el(17))[40:-40,40:-40]>0)&~hair&(np.arange(200)[:,None]<132)&(np.arange(200)[None]<(np.nonzero(hair.any(0))[0].mean() if hair.any() else 0)); v_=a[:200,600:800]; v_[more]=np.median(v_[hair&(r>180)],0) if (hair&(r>180)).any() else v_[more]; hair|=more; keep=np.zeros(a.shape[:2],bool); keep[:200,600:800]=hair|((cv2.dilate(hair.astype(np.uint8),el(5))>0)&~skin(a[:200,600:800])&~green(a[:200,600:800])); y,x=np.mgrid[:len(a),:a.shape[1]]; mid=600+np.nonzero(hair.any(0))[0].mean() if hair.any() else 712; on=(x>620)&(x<min(712,mid))&(y<172); rgb=a[140:176,600:760].astype(int); c_=(rgb[...,2]>rgb[...,0]+4)&(rgb[...,0]>60); col=np.zeros(a.shape[1],bool); col[600:760]=cv2.dilate((c_.sum(0)>5).astype(np.uint8)[None],np.ones((1,5),np.uint8))[0]>0; a[on&~keep&~col[None]]=GREEN; a=torn(a,on&~keep,150,1); H=np.zeros(a.shape[:2],bool); H[:200,600:800]=hair; d_=cv2.distanceTransform((~H).astype(np.uint8),cv2.DIST_L2,5); al=(np.clip(3.4-d_,0,1)*(on&~H&green(a)))[...,None]; a=(a*(1-al)+np.float32((15,13,18))*al).clip(0,255).astype(np.uint8)
        out.append(a)
    return out
def stuck7(F):
    "seen from the side: the fist is in the crack"
    out=[]
    for i,a in enumerate(F):
        if 10<=i<=84: y,x=np.mgrid[:len(a),:a.shape[1]]; a=torn(a,(x>640)&(x<760)&(y<(270 if i<19 else 228)),712,0)
        out.append(a)
    return out
if __name__=='__main__':
    if sys.argv[1]=='stuck': write('act_brink_stuck8',stuck8(key.frames(D+'eleven/act_brink_back8.mp4'))); write('act_brink_stuck7',stuck7(key.frames(D+'eleven/act_brink_slant7.mp4')))
    if sys.argv[1]=='shovel': write('act_low_tool20',shovels(key.frames(D+'eleven/act_low_back20.mp4')))
    if sys.argv[1]=='bone': write('act_low_bone19',bones(key.frames(D+'eleven/act_low_back19.mp4')))
    if sys.argv[1]=='lever': write('act_low_lever24',levers(key.frames(D+'eleven/act_low_back24.mp4')))
