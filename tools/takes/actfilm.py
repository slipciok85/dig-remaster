"""films with three actions of one person -> out/<film>.<0,1,2>.npz: D the drawings (n x h x w x 4), t the frame of each, J joints, box; the first one is how he stands
python3 actfilm.py film ...   e.g. act_low_side1"""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2,os,time
import takes,key,canon
from views import VIEWS,COUNT
from scipy.ndimage import gaussian_filter1d as gf
NAME={'low':'low','brink':'brink','mag':'maggie'}
DROP={('act_brink_slant47',0):((78,83),),('act_low_back19',0):((16,22),(60,124)),('act_low_back19',1):((14,20),(90,96)),('act_low_back20',2):((8,12),(92,98))} # pictures in which the film is wrong
TWICE={('act_brink_slant57',1),('act_brink_slant56',0),('act_brink_slant55',2),('act_low_slant55',1),('act_low_slant55',2),('act_low_side54',1),('act_low_side54',2),('act_low_slant54',0),('act_low_slant54',2),('act_low_back54',0),('act_low_back54',1),('act_low_slant53',1),('act_mag_slant53',0),('act_low_slant52',2),('act_mag_slant45',1),('act_low_back45',0),('act_mag_slant43',1),('act_mag_slant43',2),('act_low_slant43',0),('act_brink_slant40',1),('act_brink_slant40',2),('act_low_back40',0),('act_low_back40',2),('act_mag_slant40',0),('act_mag_slant40',1),('act_brink_slant37',1),('act_brink_slant37',2),('act_mag_slant37',0),('act_mag_slant37',2),('act_low_slant37',0),('act_low_slant37',1),('act_brink_back8',2),('act_low_back24',2),('act_mag_slant7',2),('act_low_slant23',1),('act_low_slant23',2),('act_low_slant3',0),('act_low_slant3',2),('act_low_back5',2),('act_low_front7',2)}
LIKE={'act_brink_slant57':'act_brink_slant41.0','act_brink_slant56':'act_brink_slant41.0','act_brink_slant55':'act_brink_slant41.0','act_low_slant55':'act_low_side9.1','act_low_side54':'act_low_side9.1','act_low_slant54':'act_low_slant23.0','act_low_slant53':'act_low_side9.1','act_mag_slant53':'act_mag_slant43.0','act_low_back45':'act_low_back20.0','act_brink_slant44':'act_brink_slant41.0','act_brink_slant38':'act_brink_slant2.0','act_mag_behind21':'act_mag_slant1.0','act_brink_back21':'act_brink_slant1.0','act_low_shovel18':'act_low_slant2.1','act_low_shovel13':'act_low_slant2.1','act_low_shovel15':'act_low_slant2.1','act_brink_shovel4':'act_brink_slant2.0','act_low_slant43.1':'act_low_side9.1','act_low_slant43.2':'act_low_back20.0'}
OPENP={('act_brink_slant57',0),('act_brink_slant56',1),('act_brink_slant55',0),('act_brink_slant55',1),('act_low_side54',0),('act_low_slant54',1),('act_low_slant53',0),('act_mag_slant53',1),('act_low_slant52',0),('act_low_slant52',1),('act_mag_slant45',0),('act_low_back45',1),('act_brink_slant44',0),('act_brink_slant44',1),('act_brink_slant44',2),('act_mag_slant43',0),('act_low_slant43',1),('act_low_slant43',2),('act_brink_slant38',0),('act_brink_slant38',1),('act_brink_slant38',2),('act_low_slant35',0),('act_low_slant35',1),('act_low_slant35',2),('act_mag_slant7',1),('act_low_back19',0),('act_brink_back8',0),('act_brink_back8',1)} # she stays there on her knees
RAWP={('act_brink_slant57',0),('act_brink_slant56',1),('act_brink_slant55',0),('act_brink_slant55',1),('act_low_slant55',0),('act_low_side54',0),('act_low_slant54',1),('act_low_slant53',0),('act_mag_slant53',1),('act_low_back45',1),('act_brink_slant44',0),('act_brink_slant44',1),('act_brink_slant44',2),('act_low_slant43',1),('act_low_slant43',2),('act_low_slant35',2),('act_brink_slant38',0),('act_brink_slant38',1),('act_brink_slant38',2)} # the shovel stands there beside him
FROM={('act_brink_slant57',0):('act_brink_slant1.0','slant',93,False),('act_brink_slant56',1):('act_brink_slant44.1','slant',88,False),('act_brink_slant55',0):('act_brink_slant1.0','slant',93,False),('act_brink_slant55',1):('act_brink_slant44.1','slant',88,False),('act_low_slant55',0):('act_low_slant53.0','slant',1,True),('act_low_side54',0):('act_low_side9.2','side',96,False),('act_low_slant54',1):('act_low_slant23.0','slant',60,False),('act_low_slant53',0):('act_low_slant43.1','slant',123,False),('act_low_slant43',1):('act_low_side9.1','side',36,False),('act_low_slant43',2):('act_low_back20.0','back',79,True)} # the first picture is this one of another film, seen in a mirror or not: size, place and colours are those of that one
SCALED={'act_mag_slant53':('act_mag_slant43.0','slant',1.,((0.,0.),(1145.,285.)),(0.,14.)),'act_low_back45':('act_low_back20.0','back',.5*1000/536,((0.,0.),(550.,465.+220)),(0.,0.)),'act_brink_slant44':('act_brink_slant41.0','slant',1.16,((304.,628.),(797.,628.),(1240.,632.)),(-28.,-15.,-12.))} # he never stands as in the paintings: so much larger than in that film he is drawn here, where the ground below him is, in pixels of the film, and how far his head is turned in the first picture
LIES={('act_brink_slant55',0):27} # up to that picture
UP={('act_low_back42',0):((0,980.),(24,980.),(52,772.5),(200,772.5)),('act_mag_slant45',0):((0,492.),(104,992.),(200,992.)),('act_low_back45',1):((0,465.),(88,992.),(200,992.))} # the ground below him, in pixels of the film: he steps up, or the two climb down: evenly, so that every boot that stands stays where it is
LOWER=('act_mag_slant45','act_low_back45'); DOWN=220 # they get down: room above them, because each picture is taken up to the same ground
RAW=('act_low_side27',) # the first picture is only how he stands, for size and colours: there is nothing between it and the others
OPEN=('act_brink_slant47','act_low_back39','act_low_slant28','act_low_slant30','act_low_slant31','act_low_slant32','act_brink_slant9','act_low_back34','act_low_side27','act_low_slant27','act_low_side9','act_brink_slant3','act_mag_back4','act_low_slant16')
AWAY=('act_low_slant55','act_brink_slant40','act_low_back40','act_mag_slant40') # he takes steps, and stands somewhere else in the end
def person(film,j=None): _,p,s=film.split('_')[:3]; s=s.rstrip('0123456789'); return NAME[p],VIEWS.get('%s.%s'%(film[4:],j),'slant' if s=='shovel' else s)
def legs(m): h=len(m); ys=np.nonzero(m.any(1))[0]; y0,h=ys[0],ys[-1]-ys[0]; c=np.nonzero(m[y0+int(h*.66):y0+int(h*.97)].sum(0)>h*.02)[0]; return (c[0]+c[-1])/2
def apart(C,film):
    "the three of them, each by himself, as long as they do not touch each other: who comes from where he was"
    n,h,w=C.shape[:3]; N=COUNT.get(film,3); out=[np.zeros_like(C) for _ in range(N)]; last=[n]*N; was=None
    for i in range(n):
        m=(C[i,...,3]>0).astype(np.uint8); q,l,st,ce=cv2.connectedComponentsWithStats(m,connectivity=8); big=[k for k in range(1,q) if st[k,4]>4000 and not (film in ('act_low_slant35','act_brink_slant38') and st[k,2]<110)] # the shovel that stands there by itself is nobody
        if was is None:
            big=sorted(big,key=lambda k:ce[k,0]); assert len(big)==N,(film,len(big)); own={k:j for j,k in enumerate(big)}
        else:
            own={}
            for k in big:
                a=[int((was[j]&(l==k)).sum()) for j in range(N)]; j=int(np.argmax(a)); own[k]=j
                for o in range(N):
                    if o!=j and a[o]>.25*was[o].sum() and a[o]>1500: last[o]=min(last[o],i); last[j]=min(last[j],i)
        mid=[np.mean([ce[k,0] for k in big if own[k]==j]) if any(own[k]==j for k in big) else None for j in range(N)]
        for k in range(1,q):
            if k in own or st[k,4]<12 or film in ('act_low_side10','act_low_shovel13','act_low_shovel15','act_low_shovel18','act_brink_shovel4'): continue
            x0,y0,ww,hh=st[k,:4]; best=min(range(N),key=lambda j:min([np.hypot(max(0,st[b,0]-x0-ww,x0-st[b,0]-st[b,2]),max(0,st[b,1]-y0-hh,y0-st[b,1]-st[b,3])) for b in big if own[b]==j] or [1e9])); own[k]=best
        new=[]
        for j in range(N):
            M=np.isin(l,[k for k in own if own[k]==j]); 
            if i<last[j]: out[j][i][M]=C[i][M]
            new.append(M if M.any() else was[j])
        was=new
    # nobody whose hand has left the picture
    ok=[]
    for j in range(N): a=out[j][...,3]; edge=(a[:,2:-2,:2]>60).sum((1,2))+(a[:,2:-2,-2:]>60).sum((1,2))+(a[:,:2]>60).sum((1,2)); g=np.arange(n)<last[j]; g&=edge<3; g&=a.reshape(n,-1).max(1)>0; ok.append(g)
    return out,ok
PARTS=lambda film:'/home/claude/work/drawn/fig/%s.parts.pkl'%film
def cutparts(film):
    "those that held each other, see pairs.py: every picture is there and they run backwards"
    import pose,pickle; p,s=person(film)
    for j,o in enumerate(pickle.load(open(PARTS(film),'rb'))):
        P=o['P']; c=takes.arts()[p,s]; A=c['box']; ys,xs=np.nonzero(P[0,...,3]>127); b=(xs.min(),ys.min(),xs.max()+1,ys.max()+1); sx,sy=(A[2]-A[0])/(b[2]-b[0]),(A[3]-A[1])/(b[3]-b[1]); root=((c['middle']-A[0])/sx+b[0],(c['sole']-A[1])/sy+b[1]); T=pose.track(P); np.savez_compressed('/home/claude/work/drawn/fig/%s.%d_%s_%s.npz'%(film,j,p,s),P=P,T=T,frames=o['frames'],root=root,sx=sx,sy=sy,at=o['at'],film=np.float32((o['mirror'],o['W'],o['x0'])),up=o['up']); print(film,j,P.shape,'ratio %.3f'%(sx/sy),flush=True)
def cut(film):
    if os.path.exists(PARTS(film)): return cutparts(film)
    import pose; C=key.film(film); C=np.pad(C,((0,0),(DOWN,0),(0,0),(0,0))) if film in LOWER else C; n,h,w=C.shape[:3]; out,ok=apart(C,film)
    for j,Q in enumerate(out):
        if (film,j) in TWICE: continue
        p,s=person(film,j)
        for lo,hi in DROP.get((film,j),()): ok[j][lo:hi]=False
        if (film,j) in LIES: # what lies on the ground in the film before he takes it: in the game it is not there yet
            Q=Q.copy()
            for i in range(LIES[film,j]):
                q=Q[i].astype(int); m=(np.minimum(q[...,0],q[...,2])-q[...,1]>28)&(q[...,3]>20); m[:572]=False; m[:,212:]=False; m=cv2.dilate(m.astype(np.uint8),np.ones((7,7),np.uint8))>0; Q[i][m]=0; k,l_,s_,_=cv2.connectedComponentsWithStats((Q[i,...,3]>0).astype(np.uint8),connectivity=8)
                for u in range(1,k):
                    if s_[u,4]<900 and s_[u,0]<212 and s_[u,1]>560: Q[i][l_==u]=0
        Q=Q[ok[j]]; frames=np.nonzero(ok[j])[0]
        if len(frames)<n: print(film,j,'%d of %d frames, gap at %s'%(len(frames),n,frames[1:][np.diff(frames)>1][:3]))
        a=Q[...,3].max(0)>0; ys,xs=np.nonzero(a); y0,y1,x0,x1=max(0,ys.min()-4-(DOWN-10)*(film in LOWER)),min(h,ys.max()+5),max(0,xs.min()-4),min(w,xs.max()+5); P=Q[:,y0:y1,x0:x1].copy(); c=takes.arts()[p,s]; one=P[0,...,3]>127
        if (film,j) in RAWP: _,l_,s_,_=cv2.connectedComponentsWithStats(one.astype(np.uint8),connectivity=8); one=l_==1+int(np.argmax(s_[1:,4]))
        ys,xs=np.nonzero(one); b=(xs.min(),ys.min(),xs.max()+1,ys.max()+1); A=c['box']; sx,sy=(A[2]-A[0])/(b[2]-b[0]),(A[3]-A[1])/(b[3]-b[1]); root=((c['middle']-A[0])/sx+b[0],(c['sole']-A[1])/sy+b[1])
        if film=='act_low_shovel18': q=np.nonzero((out[1][0,...,3]>127).any(1))[0]; sy=(A[3]-A[1])/(q[-1]+1-q[0]) # the other two bend down in the first picture
        if 'shovel' in film: a0=canon.ref(p,s)[0]; sx=sy*1.054; root=(legs(P[0,...,3]>127)-(legs(a0[...,3]>127)-c['middle'])/sx,root[1])
        more={}
        if (film,j) in FROM: more['M'],more['tilt']=borrowed(P[0],*FROM[film,j],p); sx,sy=more['M'][0,0]/canon.FX,more['M'][1,1]/canon.FY; root=((350-more['M'][0,2])/more['M'][0,0],(640-more['M'][1,2])/more['M'][1,1])
        if film in SCALED: more['M'],more['tilt']=scaled(film,j,(x0,y0),p); sx,sy=more['M'][0,0]/canon.FX,more['M'][1,1]/canon.FY; root=((350-more['M'][0,2])/more['M'][0,0],(640-more['M'][1,2])/more['M'][1,1])
        if (film,j) in UP: # each picture so much lower as the ground has come up below him
            g=np.interp(frames,*zip(*UP[film,j])); d=np.round(g[0]-g).astype(int); P=np.concatenate([P,np.zeros((len(P),max(0,d.max()))+P.shape[2:],np.uint8)],1); P=np.stack([np.concatenate([np.zeros((v,)+q.shape[1:],np.uint8),q[:len(q)-v]]) if v>=0 else np.concatenate([q[-v:],np.zeros((-v,)+q.shape[1:],np.uint8)]) for q,v in zip(P,d)]); u_=np.nonzero(P[...,3].max((0,2)))[0]; r0=max(0,int(u_[0])-4) if film in LOWER else 0; P=P[:,r0:int(u_[-1])+5]; y0+=r0; root=(root[0],root[1]-r0)
            if 'M' in more and r0: more['M']=more['M'].copy(); more['M'][1,2]+=more['M'][1,1]*r0
            more['up']=(d.max()-d).astype(np.float32)
        T=pose.track(P); np.savez_compressed('/home/claude/work/drawn/fig/%s.%d_%s_%s.npz'%(film,j,p,s),P=P,T=T,frames=frames,root=root,sx=sx,sy=sy,at=(x0,y0),**more); print(film,j,P.shape,'ratio %.3f'%(sx/sy),flush=True)
def scaled(film,j,at,p):
    "size and place without a picture in which he stands"
    name,sight,r,G,H=SCALED[film]; m=canon.Clip(name,p,sight,frames=[0]).M; a,d=m[0,0]/r,m[1,1]/r; return np.float32([[a,0,350-a*(G[j][0]-at[0])],[0,d,640-d*(G[j][1]-at[1])]]),float(np.radians(H[j]))
def borrowed(a,name,sight,frame,mirror,p):
    "from the film to the space of the drawings, by way of the picture of the other film that this one began with; and how far his head is turned there"
    c=canon.Clip(name,p,sight,like=LIKE.get(name) or LIKE.get(name.rsplit('.',1)[0]),frames=[0]); z=np.load('/home/claude/work/drawn/fig/%s_%s_%s.npz'%(name,p,sight)); k=int(np.argmin(np.abs(z['frames']-frame))); b=z['P'][k]; b=b[:,::-1] if mirror else b; w=b.shape[1]
    g=lambda q,n:cv2.GaussianBlur(np.pad((q[...,:3]@np.float32((.3,.5,.2)))*(q[...,3]/255.)+(255-q[...,3])*.55,((n,n),(n,n)),constant_values=140.).astype(np.float32)/255,(0,0),1.2); box=lambda q:(lambda y,x:(x.min(),y.min(),x.max()+1,y.max()+1))(*np.nonzero(q[...,3]>127)); A,B=box(a),box(b); u,v=(B[2]-B[0])/(A[2]-A[0]),(B[3]-B[1])/(A[3]-A[1]); n=40
    Q=np.float32([[1/u,0,A[0]+n-(B[0]+n)/u],[0,1/v,A[1]+n-(B[1]+n)/v]]); cc,Q=cv2.findTransformECC(g(b,n),g(a,n),Q,cv2.MOTION_AFFINE,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,300,1e-7),None,5); X=np.float64([[1/Q[0,0],0,n-Q[0,2]/Q[0,0]-(0 if True else 0)],[0,1/Q[1,1],n-Q[1,2]/Q[1,1]]])
    X[:,2]=[(n-Q[0,2])/Q[0,0]-n,(n-Q[1,2])/Q[1,1]-n]; print(name,k,'is the first picture: sure %.4f, scale %.4f %.4f (boxes %.4f %.4f)'%(cc,X[0,0],X[1,1],u,v)); M=np.float64(c.M)
    if mirror: M=np.float64([[M[0,0],0,700-(M[0,0]*(w-1)+M[0,2])],[0,M[1,1],M[1,2]]])
    return np.float32([[M[0,0]*X[0,0],0,M[0,0]*X[0,2]+M[0,2]],[0,M[1,1]*X[1,1],M[1,1]*X[1,2]+M[1,2]]]),float(c.tilt[k])*(-1 if mirror else 1)
def smooth(x): x=np.clip(x,0,1); return x*x*(3-2*x)
def there(film,j): p,s=person(film,j); return (film,j) not in TWICE and os.path.exists('/home/claude/work/drawn/fig/%s.%d_%s_%s.npz'%(film,j,p,s))
def build(film):
    held=os.path.exists(PARTS(film))
    import mid
    for j in range(3):
        if not there(film,j): continue
        p,s=person(film,j); base=np.load('/home/claude/work/drawn/out/%s_%s.npz'%(p,s)); S=base['idle_D'][0]; Js=base['idle_J'][0]; sb=base['box']
        c=canon.Clip('%s.%d'%(film,j),p,s,like=LIKE.get('%s.%d'%(film,j)) or LIKE.get(film),frames=list(range(len(np.load('/home/claude/work/drawn/fig/%s.%d_%s_%s.npz'%(film,j,p,s))['frames']))) if held else None); D=c.D; b=(min(c.x0,int(sb[0])),min(c.y0,int(sb[1])),max(c.x0+D.shape[2],int(sb[2])),max(c.y0+D.shape[1],int(sb[3]))); b=(b[0]-260,b[1],b[2]+260,b[3]) if film in AWAY else b; H,W=b[3]-b[1],b[2]-b[0]
        def put(q,x0,y0): o=np.zeros((H,W,4),np.uint8); o[y0-b[1]:y0-b[1]+q.shape[0],x0-b[0]:x0-b[0]+q.shape[1]]=q; return o
        E=[put(q,c.x0,c.y0) for q in D]; Z=put(S[:sb[3]-sb[1],:sb[2]-sb[0]],int(sb[0]),int(sb[1])); J=np.concatenate([gf(c.J[...,:2],1.1,axis=0,mode='nearest'),gf(c.head,1.1,axis=0,mode='nearest')[:,None]],1)[c.I]; t=np.array(c.I,float)
        # what does not move yet, or no more, is left out
        f=lambda q:cv2.resize(q.astype(np.float32)*(q[...,3:]/255.),None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA); Z0=E[0] if 'shovel' in film else Z; M=np.array([np.abs(f(q)-f(Z0)).mean() for q in E]); top=np.percentile(M,95); on=np.nonzero(M>.10*top)[0]; lo=(max(0,on[0]-3) if film not in RAW else 1) if (film,j) not in RAWP else 0; hi=len(E) if film in OPEN or (film,j) in OPENP else min(len(E),on[-1]+5); lo,hi=(0,len(E)) if held else (lo,hi); E,J,t=E[lo:hi],J[lo:hi],t[lo:hi]
        m=4; x=smooth((np.arange(m)+1)/(m+1)); 
        if 'shovel' not in film and film not in RAW and (film,j) not in RAWP:
            A=mid.between([(Z,E[k],float(x[k])) for k in range(m)],1); A[0]=Z
            for k in range(m): E[k]=A[k]; J[k]=Js*(1-x[k])+J[k]*x[k]
        if film in AWAY: # there he stands as he did in the beginning, so far beside it
            a_=lambda q:cv2.GaussianBlur(q[...,3].astype(np.float32),(0,0),2); (dx,dy),sure=cv2.phaseCorrelate(a_(Z),a_(E[-1])); near=min(((np.abs(f(np.roll(Z,(v,u),(0,1)))-f(E[-1])).mean()),u,v) for u in range(int(dx)-3,int(dx)+5) for v in range(int(round(dy))-2,int(round(dy))+3)); u,v=near[1:]
            Z=np.roll(Z,(v,u),(0,1)); Js=Js+np.float32((u/canon.FX,v/canon.FY)); M=np.array([np.abs(f(q)-f(Z)).mean() for q in E]); hi=min(len(E),np.nonzero(M>.10*M.max())[0][-1]+5); E,J,t=E[:hi],J[:hi],t[:hi]
            g=J[:,27:29,0].mean(1)-J[0,27:29,0].mean(); g=gf(g,1.5,mode='nearest'); g*=np.sign(u); g=np.maximum.accumulate(np.clip(g,0,None)); away=np.sign(u)*g*(abs(u)/canon.FX)/max(1e-3,g[-1]); print(film,j,'stands %d %d beside it, sure %.2f, off %.2f; there after %d of %d'%(u,v,sure,near[0],hi,len(M)))
        if film not in OPEN and (film,j) not in OPENP and 'shovel' not in film and not held:
            A=mid.between([(E[-m+k],Z,float(x[k])) for k in range(m)],1); A[-1]=Z
            for k in range(m): E[-m+k]=A[k]; J[-m+k]=J[-m+k]*(1-x[k])+Js*x[k]
        E=np.stack(E); more=dict(gone=away.astype(np.float32)) if film in AWAY else {}; f_='/home/claude/work/drawn/fig/%s.pole.npz'%film
        if os.path.exists(f_): # what he holds in his hands, see pole.py: a point of it and the way it goes, from the ground point as the joints
            L=np.load(f_)['L'][:,j]; z=np.load('/home/claude/work/drawn/fig/%s.%d_%s_%s.npz'%(film,j,p,s)); M=c.M; I=z['frames'][t.astype(int)]; a=np.stack([L[I,0]-z['at'][0],L[I,1]-z['at'][1]],1); e=a+L[I,2:4]*L[I,4:5]; g=a+L[I,2:4]*L[I,5:6]; to=lambda q:np.stack([(q[:,0]*M[0,0]+M[0,2]-350)/canon.FX,(q[:,1]*M[1,1]+M[1,2]-640)/canon.FY],1); more['pole']=np.concatenate([to(e),to(g)],1).astype(np.float32) # its left and its right end
            # the middle between his fists on it. Where one of them was not found: as in the pictures before and after
            f=L[:,7:9].copy(); w_=f[:,1]-f[:,0]; f[~((w_>75)&(w_<225))]=np.nan; q=np.nonzero(np.isfinite(L[:,7])|np.isfinite(L[:,8]))[0]; ok=np.nonzero(np.isfinite(f[:,0]))[0]; held=np.zeros(len(L),bool); held[:q[-1]+1]=True; mid_=np.interp(np.arange(len(L)),ok,f[ok].mean(1)); u=np.where(held,mid_,np.nan)[I]; more['grip']=to(a+L[I,2:4]*u[:,None]).astype(np.float32); print('held until',int(np.nonzero(np.isfinite(u))[0][-1]),'of',len(u))
            if j==1: # the boots are hidden by it for a moment, and they do not move
                low=more['pole'][:,[1,3]].mean(1); at=np.nonzero(low>-93)[0]
                if len(at):
                    k0=at[0]-1; H_=E.shape[1]; E=E.copy()
                    for k in range(at[0],len(E)): soft=np.clip((np.arange(H_)+b[1]-max(-68,low[k]-24))/10.,0,1)[:,None,None]; E[k]=np.round(E[k]*(1-soft)+E[k0]*soft).astype(np.uint8)
                    print('boots of',k0,'from',at[0],'on')
        if held: # forwards again. Where it is in the film, so that the two of them can be laid side by side as they were
            z=np.load('/home/claude/work/drawn/fig/%s.%d_%s_%s.npz'%(film,j,p,s)); more=dict(M=np.float64((c.M[0,0],c.M[0,2],c.M[1,1],c.M[1,2])),at=z['at'],film=z['film'],up=z['up'][::-1],frames=z['frames'][::-1]); E,J,t=E[::-1],J[::-1],z['frames'][::-1].astype(float)
        if (film,j) in UP: more['up']=np.load('/home/claude/work/drawn/fig/%s.%d_%s_%s.npz'%(film,j,p,s))['up'][t.astype(int)]; more['sy']=np.float32(c.M[1,1]/canon.FY)
        np.savez_compressed('/home/claude/work/drawn/out/%s.%d.npz'%(film,j),D=E,J=J.astype(np.float32),t=t,box=np.int32(b),**more); print(film,j,'%d of %d drawings, %s'%(len(E),len(c.I),c.note),flush=True)
def sheet(film,k=.32,cols=20):
    R=[]
    for j in range(3):
        if not there(film,j): continue
        D=np.load('/home/claude/work/drawn/out/%s.%d.npz'%(film,j))['D']; I=np.linspace(0,len(D)-1,cols).round().astype(int); T=[]
        for i in I: o=key.on(D[i].astype(np.float32),(96,82,80)); o=cv2.resize(o,None,fx=k,fy=k,interpolation=cv2.INTER_AREA).clip(0,255).astype(np.uint8)[...,::-1].copy(); cv2.putText(o,str(i),(3,13),0,.42,(255,255,255),1); T.append(o)
        R.append(np.vstack([np.hstack(T[:cols//2]),np.hstack(T[cols//2:])]))
    w=max(r.shape[1] for r in R); R=[np.pad(r,((0,0),(0,w-r.shape[1]),(0,0))) for r in R]; cv2.imwrite('/tmp/%s.jpg'%film,np.vstack(R),[1,88])
if __name__=='__main__':
    for f in sys.argv[1:]:
        t0=time.time(); cut(f); build(f); sheet(f); print(f,'%d s'%(time.time()-t0),flush=True)
