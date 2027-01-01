"""Brink without his left hand, as he is after room 64 (the costumes 17, 188 and 305 to 313 of the game): for every drawing of his what is laid over it, a bandage where his hand was and what is seen behind it now.
python3 stump.py make -> av1/stump.<movement>.<0: he is drawn as he is, 1: mirrored>.npz + .ivf; python3 stump.py sheet out.jpg movement ..."""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2,os,time,re,subprocess
from scipy import ndimage as nd
from scipy.ndimage import gaussian_filter1d as gf
O='/home/claude/work/drawn/out/'; AV='/home/claude/work/drawn/av1/'; W,H=112,120 # the piece that is laid on
PLATE={'act.brink_slant9.2':40} # the drawing in which nothing is before his legs
DARK=np.float32((26,20,32)); LIGHT=np.float32((207,195,191)); SHADE=np.float32((174,165,170)); BLOOD=np.float32((82,32,28))
def skin(q):
    r,g,b,a=[q[...,k].astype(np.float32) for k in range(4)]; return (a>200)&(r>120)&(b>.34*r)&(g>.40*r)&(g<.80*r)&(r-b>38)&(r-g>28)
def cloth(q):
    r,g,b,a=[q[...,k].astype(np.float32) for k in range(4)]; return (a>200)&(b>=r-6)&(np.maximum(np.maximum(r,g),b)>66)
def spots(q,head):
    "the hands that are seen: (middle, mask), the largest first; and whether one is at his face"
    m=cv2.morphologyEx(skin(q).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)); n,l,s,c=cv2.connectedComponentsWithStats(m,connectivity=8); R=[]; face=False
    for i in range(1,n):
        if s[i,4]<150: continue
        if np.hypot(c[i,0]-head[0],(c[i,1]-head[1])*.8)<70 or (l==i)[max(0,int(head[1])-20):int(head[1])+25,max(0,int(head[0])-15):int(head[0])+15].sum()>200: face|=s[i,4]>8200; continue
        R.append((c[i].copy(),l==i,int(s[i,4])))
    return sorted(R,key=lambda r:-r[2])[:4],face
def follow(D,J,b,side,sight,behind=None):
    "which of them is his: side 0 his left hand, 1 the other one. Both are followed at once; the arm on this side of him is always seen. -> for every drawing its mask or None"
    near={'slant':0,'side':0,'back':1}.get(sight); behind=sight in ('back','behind') if behind is None else behind; P=[None]*len(D); F=[]; at=lambda j,k:np.array([j[k,0]*1.10-b[0],j[k,1]*1.15-b[1]]); T=[None,None]; V=[np.zeros(2),np.zeros(2)]; lost=[0,0]
    for i,(q,j) in enumerate(zip(D,J)):
        R,f=spots(q,(j[33,0]*1.10-b[0],j[33,1]*1.15-b[1])); F.append(f); best=None
        if T[0] is None and T[1] is None: # he stands there: the one to the right is his left one, seen from behind it is the other way round
            L=sorted([r for r in R if r[2]>300],key=lambda r:r[0][0]); mid=(at(j,23)[0]+at(j,24)[0])/2; k=[None,None]
            if len(L)>=2: k=[L[-1],L[0]] if not behind else [L[0],L[-1]]
            elif len(L)==1: k[(0 if (L[0][0][0]>mid)!=behind else 1)]=L[0]
            best=(0,k)
        else:
            def cost(t,r):
                if r is None: return 260. if t==near else 62.+6*min(4,lost[t])
                e=at(j,(15,16)[t]); g=np.hypot(*(r[0]-e)); return (np.hypot(*(r[0]-T[t]-V[t]))+.25*g if T[t] is not None else g+20)*(1/(1+.15*min(4,lost[t])))+(0 if r[2]>400 else 14)
            for u in [None]+R:
                for v in [None]+R:
                    if u is not None and u is v: continue
                    c=cost(0,u)+cost(1,v)
                    if best is None or c<best[0]: best=(c,[u,v])
        for t in (0,1):
            r=best[1][t]
            if r is None: lost[t]+=1; V[t]=V[t]*.5; continue
            V[t]=(r[0]-T[t])*.6 if T[t] is not None and not lost[t] else np.zeros(2); T[t]=r[0]; lost[t]=0
        if best[1][side] is not None: P[i]=best[1][side][1]
    return P,F
def frame_of(q,m,j,b,side):
    "of one hand: the middle of the cuff, which way it points, how long and how wide it is"
    e=np.array([j[(13,14)[side],0]*1.10-b[0],j[(13,14)[side],1]*1.15-b[1]]); ys,xs=np.nonzero(m); c=np.array([xs.mean(),ys.mean()]); d=e-c; d/=max(1e-3,np.hypot(*d)); ring=cv2.dilate(m.astype(np.uint8),np.ones((15,15),np.uint8))>0; s=ring&cloth(q)
    vy,vx=np.nonzero(s)
    if len(vx)>12:
        u=np.stack([vx-c[0],vy-c[1]],1); u/=np.maximum(1e-3,np.hypot(u[:,0],u[:,1]))[:,None]; w=np.clip(u@d-.25,0,1)
        if w.sum()>4: cuff=np.array([(vx*w).sum()/w.sum(),(vy*w).sum()/w.sum()])
        else: cuff=c+d*22
    else: cuff=c+d*22
    a=c-cuff; a/=max(1e-3,np.hypot(*a)); t=(xs-cuff[0])*a[0]+(ys-cuff[1])*a[1]; n=(xs-cuff[0])*-a[1]+(ys-cuff[1])*a[0]; return np.array([*cuff,a[0],a[1],np.percentile(t,97),np.percentile(np.abs(n-np.median(n)),92),np.median(n)])
def without(q,m,f,plate=None,whole=True):
    "the drawing without that hand: RGBA, and where it has changed"
    h,w=m.shape; q=q.astype(np.float32); cx,cy,ax,ay,L,wide,off=f; Y,X=np.mgrid[:h,:w].astype(np.float32); T=(X-cx)*ax+(Y-cy)*ay; N=(X-cx)*-ay+(Y-cy)*ax-off
    near=cv2.dilate(m.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))>0; lum=q[...,:3].max(2); hand=nd.binary_fill_holes(m|(near&(lum<92)&(T>-2)&~cloth(q)&(q[...,3]>20))|(near&(q[...,3]>0)&(q[...,3]<235)&(T>0))); hand&=T>-3
    skin_=np.where(m,lum,0); lit=np.percentile(lum[m],80) if m.any() else 220.
    # the bandage is the same in every drawing: a short thing with a round end. sd: how far a point is from its edge
    t0,cap,r=30.,16.5,15.6; sd=np.where(T<t0,np.abs(N)-r*(1-.10*np.clip(-T/12+.6,0,1)),(np.sqrt(((T-t0)/cap)**2+(N/r)**2)-1)*r); S=hand&(sd<-.5)&(T>-1); V=hand&~S; out=q.copy(); al=q[...,3]>127; solid=al&~hand
    # what is behind it
    V|=(cv2.dilate(V.astype(np.uint8),np.ones((7,7),np.uint8))>0)&~S&(q[...,3]>0)&(~cloth(q)|(T>.5*L))&(T>1); solid&=~V
    if V.any():
        ys=np.nonzero(V.any(1))[0]; ylo,yhi=ys[0],ys[-1]; edge={}
        for sgn in (-1,1): # the outline of what is there, from the rows below: it goes on upwards
            R=[]
            for y in range(yhi+2,min(h,yhi+36)):
                xs=np.nonzero(solid[y])[0]
                if not len(xs): continue
                x0,x1=np.nonzero(V.any(0))[0][[0,-1]]; e=[x for x in xs[(xs>=x0-26)&(xs<=x1+26)] if (sgn>0 and (x+1>=w or not solid[y,x+1])) or (sgn<0 and (x==0 or not solid[y,x-1]))]
                if e: R.append((y,e[-1] if sgn>0 else e[0]))
            if len(R)>=8: y_,x_=np.array(R,float).T; k=np.polyfit(y_,x_,1) if y_.std()>2 else (0,x_.mean()); k=(float(np.clip(k[0],-.6,.6)),0); edge[sgn]=(k[0],float(np.median(x_-k[0]*y_)))
        wide_=cv2.dilate(hand.astype(np.uint8),np.ones((9,9),np.uint8))>0; r_,g_,b_=q[...,0],q[...,1],q[...,2]; fill=np.zeros((h,w),bool); src=solid&~wide_&(lum>66)&(((r_>105)&(g_<.62*r_)&(b_<.38*r_))|(cloth(q)&(T>.35*L))); src=cv2.erode(src.astype(np.uint8),np.ones((3,3),np.uint8))>0
        for y in range(ylo,yhi+1):
            xs=np.nonzero(V[y])[0]
            if not len(xs): continue
            row=hand[y]|(wide_[y]&al[y]&(lum[y]<66))
            for run in np.split(xs,np.nonzero(np.diff(xs)>1)[0]+1):
                a,b=run[0],run[-1]; u=a-1; v=b+1
                while u>0 and row[u]: u-=1
                while v<w-1 and row[v]: v+=1
                le=u>0 and al[y,max(0,u-1)]; ri=v<w-1 and al[y,min(w-1,v+1)] # what there is to both sides of his arm
                if le and ri: fill[y,a:b+1]=True
                elif le: x=int(round(edge[1][0]*y+edge[1][1])) if 1 in edge else u+4; fill[y,a:max(a,min(b+1,x+1))]=True
                elif ri: x=int(round(edge[-1][0]*y+edge[-1][1])) if -1 in edge else v-4; fill[y,min(b+1,max(a,x)):b+1]=True
        fill=(cv2.medianBlur(fill.astype(np.uint8),7)>0)|(cv2.erode(fill.astype(np.uint8),np.ones((3,3),np.uint8))>0); fill&=V; gone=V&~fill; big=cv2.morphologyEx((gone|(~al&~hand)).astype(np.uint8),cv2.MORPH_OPEN,np.ones((7,7),np.uint8))>0; fill|=gone&~(cv2.dilate(big.astype(np.uint8),np.ones((5,5),np.uint8))>0)
        if src.any():
            i=nd.distance_transform_edt(~src,return_distances=False,return_indices=True); c=q[...,:3][i[0],i[1]]; c=cv2.GaussianBlur(c,(0,0),1.6)
            if plate is not None: # his legs stand still in this film, and in another drawing nothing is before them
                ring=(cv2.dilate(hand.astype(np.uint8),np.ones((41,41),np.uint8))>0)&~wide_&(q[...,3]>200)&(r_>105)&(g_<.62*r_)&(b_<.38*r_); best=(1e9,0,0)
                if ring.sum()>200:
                    for dy in range(-5,6):
                        for dx in range(-5,6):
                            g=np.roll(plate,(dy,dx),(0,1)); e=np.abs(g[...,:3][ring].astype(np.float32)-q[...,:3][ring].astype(np.float32)).mean()
                            if e<best[0]: best=(e,dx,dy)
                    g=np.roll(plate,best[1:][::-1],(0,1)); ok=(g[...,3]>200)&~(cv2.dilate(skin(g).astype(np.uint8),np.ones((9,9),np.uint8))>0); ok&=fill&(best[0]<16); c=c.copy(); c[ok]=g[...,:3][ok].astype(c.dtype)
            out[fill,:3]=c[fill]; out[fill,3]=255
        gone=V&~fill; out[gone]=0
        rim=fill&(cv2.dilate(big.astype(np.uint8),np.ones((5,5),np.uint8))>0); out[rim,:3]=DARK
    # as in film 41: white, wound round tightly, and one small spot at its tip
    see=np.ones((h,w),np.float32) if whole else np.clip(1.5-nd.distance_transform_edt(~hand)/2.,0,1).astype(np.float32) # half hidden behind something, it ends where the hand did
    side_=np.clip(.5-(N*(-1 if ax*.35+ay*.2<0 else 1)-4.)/5.,0,1)[...,None]; c=LIGHT*side_+SHADE*(1-side_); line_=np.zeros((h,w),np.float32)
    for at_,slope,bow in ((8.5,-.14,.010),(15.,.30,-.006),(21.,-.10,.008),(27.5,.40,-.004),(36.,.12,.012)): d_=np.abs(T-at_-slope*N+bow*N*N)/np.sqrt(1+slope*slope); line_=np.maximum(line_,np.clip(1.35-d_,0,1))
    c=c*(1-.70*line_[...,None])+np.float32((92,78,84))*.70*line_[...,None]
    tip=np.clip((1-np.sqrt(((T-t0-11.5)/4.2)**2+((N-1.5)/6.)**2))*2.6,0,1)[...,None]; c=c*(1-tip)+BLOOD*tip; edge_=np.clip((sd+2.6)/1.2,0,1)[...,None]; c=c*(1-edge_)+DARK*edge_
    cover=np.clip(.5-sd,0,1)*np.clip((T+1.2)/1.2,0,1)*see; cuff=np.clip(1.6-np.abs(T+.2),0,1)*np.clip(r+1.5-np.abs(N),0,1)*see; c=c*(1-cuff[...,None])+DARK*cuff[...,None]; cover=np.maximum(cover,cuff)[...,None]; a_=out[...,3:]/255.; b_=cover+a_*(1-cover); out[...,:3]=np.where(b_>0,(c*cover+out[...,:3]*a_*(1-cover))/np.maximum(b_,1e-3),0); out[...,3:]=b_*255
    n_,l_,st_,ce_=cv2.connectedComponentsWithStats((out[...,3]>40).astype(np.uint8),connectivity=8) # what is left of a thumb by itself
    for k_ in range(1,n_):
        if st_[k_,4]<260 and np.hypot(ce_[k_,0]-cx,ce_[k_,1]-cy)<110: out[(cv2.dilate((l_==k_).astype(np.uint8),np.ones((5,5),np.uint8))>0)&((out[...,3]<=40)|(l_==k_))]=0
    ch=np.abs(out-q).max(2)>2; soft=cv2.GaussianBlur(out[...,:3]*(out[...,3:]/255),(0,0),.6); al2=cv2.GaussianBlur(out[...,3],(0,0),.6); z=ch&(al2>4); out[z,:3]=np.clip(soft[z]*255/al2[z][:,None],0,255); out[ch,3]=al2[ch]; return out.clip(0,255).astype(np.uint8),ch
def pieces(name,take,side):
    "-> (n, H, W, 4) what is laid on, the corner of each, and which ones are no good"
    z=np.load(O+name+'.npz'); D,J,b=z[take+'_D'],z[take+'_J'],z['box']; return cut(D,J,b,side,name.split('_')[-1].split('.')[0].rstrip('0123456789'))
def cut(D,J,b,side,sight,behind=None,plate=None):
    P,F=follow(D,J,b,side,sight,behind); G=np.full((len(D),7),np.nan)
    for i,m in enumerate(P):
        if m is not None: G[i]=frame_of(D[i],m,J[i],b,side)
    usual=np.median([m.sum() for m in P if m is not None]) if any(m is not None for m in P) else 0; ok=~np.isnan(G[:,0]); A=np.zeros((len(D),H,W,4),np.uint8); C=np.zeros((len(D),2),np.int32); good=ok.copy()
    if not ok.any(): return A,C,good,F
    S=G.copy()
    for k in range(7): S[:,k]=np.interp(np.arange(len(D)),np.nonzero(ok)[0],G[ok,k])
    for k in (4,5,6): S[:,k]=gf(np.clip(S[:,k],*( (26,58),(10,24),(-9,9))[k-4]),3,mode='nearest')
    for k in (2,3): S[:,k]=gf(S[:,k],1.2,mode='nearest')
    n=np.hypot(S[:,2],S[:,3]); S[:,2]/=n; S[:,3]/=n
    for i in range(len(D)):
        if P[i] is None: C[i]=np.clip(S[i,:2]-(W//2,H//2),0,(max(0,D.shape[2]-W),max(0,D.shape[1]-H))); x,y=C[i]; q=D[i][y:y+H,x:x+W]; A[i,:q.shape[0],:q.shape[1]]=q; continue
        o,ch=without(D[i],P[i],S[i],None if plate is None else D[plate],P[i].sum()>.62*usual); c=S[i,:2]+S[i,2:4]*21; x,y=np.clip(np.round(c-(W//2,H//2)),0,(max(0,D.shape[2]-W),max(0,D.shape[1]-H))).astype(int); C[i]=x,y; q=o[y:y+H,x:x+W]; A[i,:q.shape[0],:q.shape[1]]=q; m=ch.copy(); m[y:y+H,x:x+W]=False
        if m.sum()>30: good[i]=False
    return A,C,good,F
if __name__=='__main__' and sys.argv[1]=='sheet':
    rows=[]
    for a in sys.argv[3:]:
        name,take,side,step=(a.split(':')+['0','6'])[:4] if a.count(':')<3 else a.split(':'); z=np.load(O+name+'.npz'); D=z[take+'_D']; b=z['box']; A,C,good,F=pieces(name,take,int(side)); T=[]
        for i in range(0,len(D),int(step)):
            q=D[i].copy(); x,y=C[i]; h,w=q[y:y+H,x:x+W].shape[:2]; q[y:y+H,x:x+W]=A[i,:h,:w]; g=(q[...,:3]*(q[...,3:]/255.)+np.float32((92,86,96))*(1-q[...,3:]/255.)).astype(np.uint8)[...,::-1]; y0=int(max(0,min(g.shape[0]-300,g.shape[0]*.24))); g=g[y0:y0+300]
            if side=='1': g=g[:,::-1]
            g=np.ascontiguousarray(cv2.resize(g,None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA)); m=np.nonzero(np.abs(g.astype(int)-g[0,0]).max((0,2))>12)[0]; g=g[:,max(0,m[0]-3):m[-1]+4] if len(m) else g; g=np.ascontiguousarray(g); cv2.putText(g,'%d%s%s'%(i,'' if good[i] else ' !',' face' if F[i] else ''),(2,10),0,.33,(255,255,255) if good[i] else (90,90,255),1); T.append(g)
        r=[]; w=0
        for t in T+[None]:
            if t is None or w+t.shape[1]+3>1560:
                z_=np.hstack([np.pad(u,((0,3),(0,3),(0,0))) for u in r]); z_=np.pad(z_,((0,0),(0,1560-z_.shape[1]),(0,0))); cv2.putText(z_,a,(1400,12),0,.36,(0,255,255),1); rows.append(z_); r=[]; w=0
            if t is not None: r.append(t); w+=t.shape[1]+3
        print(a,'not found in',int((~good).sum()),'of',len(D))
    cv2.imwrite(sys.argv[2],np.vstack(rows),[1,90])

def film(f):
    "a packed film -> RGBA, straight"
    z=np.load(f[:-4]+'.npz'); w,h=[int(v) for v in z['box'][2:]]; p=subprocess.Popen(['ffmpeg','-v','error','-i',f,'-f','rawvideo','-pix_fmt','yuv444p','-'],stdout=subprocess.PIPE); D=[]
    while True:
        b=p.stdout.read(w*h*6)
        if len(b)<w*h*6: break
        q=np.frombuffer(b,np.uint8).reshape(3,2*h,w); Y,U,V=[q[k,:h].astype(np.float32) for k in range(3)]; a=q[0,h:].copy(); a[a<8]=0; a[a>246]=255; R=Y+1.5748*(V-128); B=Y+1.8556*(U-128); G=(Y-.2126*R-.0722*B)/.7152; d=np.stack([R,G,B,a.astype(np.float32)],-1).round().clip(0,255).astype(np.uint8); d[a==0]=0; D.append(d)
    p.wait(); return np.stack(D),z['J'],z['box'],z['deg'] if 'deg' in z.files else None
def names():
    import glob; return [f for f in sorted(glob.glob(AV+'brink_*.ivf')+glob.glob(AV+'act.brink_*.ivf')) if 'slant41' not in f] # in film 41 he has it already
def sight_(n):
    m=re.search(r'_(front|slant|side|back|behind)',n); return m.group(1) if m else None
if __name__=='__main__' and sys.argv[1]=='make':
    from pack import frame,BLOCK
    for f in names():
        n=os.path.basename(f)[:-4]
        if len(sys.argv)>2 and not any(re.search(a,n) for a in sys.argv[2:]): continue
        t=time.time(); D,J,b,deg=film(f); s=sight_(n); behind=None if s else bool(deg is not None and len(deg) and deg[0]>90)
        for side in (0,1):
            A,C,good,F=cut(D,J,b,side,s,behind,PLATE.get(n)); o=AV+'stump.%s.%d'%(n,side); raw=b''.join(frame(p).tobytes() for p in A); w,h=W,H
            p=subprocess.run(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','yuv444p','-s','%dx%d'%(w,2*h),'-r','30','-i','-','-c:v','libaom-av1','-crf','24','-b:v','0','-usage','realtime','-cpu-used','6','-g',str(BLOCK),'-keyint_min',str(BLOCK),'-lag-in-frames','0','-row-mt','1','-threads','2','-f','ivf',o+'.ivf'],input=raw,capture_output=True); assert p.returncode==0,p.stderr.decode()[-500:]
            np.savez(o+'.npz',C=C+np.int32(b[:2])[None],good=good,face=np.array(F)); bad=[i for i in range(len(D)) if not good[i]]
            print('%s %d: %d drawings, %.0f KB, not seen in %d%s, at his face in %d'%(n,side,len(D),os.path.getsize(o+'.ivf')/1e3,len(bad),' (%d-%d)'%(bad[0],bad[-1]) if bad else '',sum(F)),'%d s'%(time.time()-t),flush=True)
