"the views from the front and from behind: both legs are layers of their own, body and arms are one drawing that bends"
from slant import *
from gait import gait_,body as whole_
MIR=lambda P,w:[(w-x,y) for x,y in P]
class Front:
    def __init__(s,c):
        s.cfg=c; sh=src(c['base']).shape[:2]; s.h,s.w=sh[0]+40,sh[1]+30; sh=(s.h,s.w); s.to=c['toward']; s.k=c.get('tilt',.15); s.sole=c['sole']+PAD; s.mid=c['middle']+PAD; s.L={}; s.X={}
        s.up=c.get('ankle',48); s.toe,s.heel=c.get('toe',72),c.get('heel',12)
        for n in ('l','r'):
            d=c[n]; q=src(d['from']); m=d.get('mirror')
            if m: q=np.ascontiguousarray(q[:,::-1]) # the frame is turned with it
            q=fit_(q,sh); P=d['outline']; W=art(d['from']).shape[1]; P=MIR(P,W-1) if m else P; J=[(W-1-x,y) for x,y in d['joints']] if m else d['joints']
            M=mask(spline(P0(P),closed=True,n=6),sh).astype(np.float32); a=np.minimum(q[...,3],M); q=np.dstack([plain(q)*(a/255)[...,None],a]).astype(np.float32)
            z=plain(q); hand=((z[...,0]>175)&(z[...,1]>98)&(z[...,2]>62)&(q[...,3]>40)).astype(np.uint8); hand=cv2.morphologyEx(hand,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); hand[int(s.sole-90):]=0
            if hand.any(): q=q*(1-cv2.GaussianBlur(cv2.dilate(hand,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))).astype(np.float32),(0,0),.7))[...,None] # an arm in the picture of the legs is not wanted
            if 1: # nor what is left of its outline
                core=cv2.morphologyEx((q[...,3]>150).astype(np.uint8),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))); nl,lb,st,_=cv2.connectedComponentsWithStats(core); big=lb==1+np.argmax(st[1:,4]); big=cv2.morphologyEx(big.astype(np.uint8),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13))); big[int(P0(d['joints'])[0][1]+70):]=1; q=q*cv2.GaussianBlur(cv2.dilate(big.astype(np.uint8),np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.6)[...,None]
            for l in d.get('lines',()):
                l=MIR(l,W-1) if m else l; e=np.zeros((sh[0]*2,sh[1]*2),np.uint8); cv2.polylines(e,[np.round(spline(P0(l),8)*32+8).astype(np.int32)],False,255,5,cv2.LINE_AA,4); e=cv2.resize(e,(sh[1],sh[0]),interpolation=cv2.INTER_AREA).astype(np.float32); e=np.minimum(e,q[...,3])/255; z=plain(q)*(1-e[...,None])+np.float32((8,6,12))*e[...,None]; q=np.dstack([z*(q[...,3:]/255),q[...,3]]).astype(np.float32)
            hx,hy=J[0]; kx,ky=J[1]; ax,ay=J[2]; end=s.up+(s.toe*s.k if s.to>0 else s.heel*s.k); J=[(hx,hy),(kx,ky),(ax,ay),(d.get('tip',ax) if not m else W-1-d.get('tip',J[2][0]),ay+end)]
            s.L[n]=Limb(q,P0(J),fix=c.get('fix',26),soft=(26,9),tone=d.get('tone',(1,1,1)))
            if 'solefrom' in c:
                u=c['solefrom']; z=src(u['from']); mm=(n=='l')!=(u['side']=='l'); z=np.ascontiguousarray(z[:,::-1]) if mm else z; z=fit_(z,sh); W2=art(u['from']).shape[1]; P=MIR(u['outline'],W2-1) if mm else u['outline']; JJ=[(W2-1-x,y) if mm else (x,y) for x,y in u['joints']]
                a=np.minimum(z[...,3],mask(spline(P0(P),closed=True,n=6),sh).astype(np.float32)); s.X[n]=Limb(np.dstack([plain(z)*(a/255)[...,None],a]).astype(np.float32),P0(JJ))
        b=c['body']; q=fit_(src(c['base']),sh); a=np.minimum(q[...,3],mask(P0(b['outline']),sh).astype(np.float32)); f=cv2.GaussianBlur(mask(P0(b['soft']),sh).astype(np.float32)/255,(0,0),b.get('softness',5)); raw=a.copy(); rc=plain(q); rx=nd.distance_transform_edt(raw<200,return_distances=False,return_indices=True); s.armC=rc[rx[0],rx[1]].astype(np.float32); a=a*(1-f); s.root=np.array([s.mid,c['hip']+PAD],np.float64)
        q=np.dstack([plain(q)*(a/255)[...,None],a]).astype(np.float32); sy=c['shoulder']; nk=c.get('neck',88)
        s.J=np.array([s.root,P0((c['middle'],(c['hip']+sy)/2+10)),P0((c['middle'],nk)),P0((c['middle'],nk-60))]); s.B=Back(q,s.J,Slant.loose(s,c['base'],sh))
        Y,X=np.mgrid[:s.h,:s.w].astype(np.float32); X=X-PAD; Y=Y-PAD; s.armw={}
        s.arms={}; s.down=(np.clip((Y-sy)/(c['hand']-sy),0,1.15)*(Y>sy)).astype(np.float32); body=np.ones(Y.shape,np.float32)
        for n,g in (('l',1),('r',-1)): # the arms are layers of their own, cut where arm and body meet
            e=np.interp(Y,[p[1] for p in c['inner'][n]],[p[0] for p in c['inner'][n]]).astype(np.float32); below_=np.clip((Y-sy-6)/8,0,1); s.arms[n]=(raw*np.clip((e-X)*g+1.2+1.8*(Y<sy+70),0,1)*np.clip(((c['middle']-X)*g),0,1)).astype(np.float32); body=np.minimum(body,1-np.clip((e-X)*g+.5,0,1)*below_)
        s.B.whole=s.B.A; s.B.A=(s.B.A*body).astype(np.float32)
        # what remains of the edge of the arm next to the hip belongs to nobody
        core=cv2.morphologyEx((raw*body>150).astype(np.uint8),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))); keep=cv2.GaussianBlur(cv2.dilate(core,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.7); s.B.A=np.where(Y>sy+72,s.B.A*keep,s.B.A).astype(np.float32)
        g=dict(arm=30.,elbow=(10.,20.),lift=40.); g.update(c.get('gait',{})); hipu=s.sole-s.root[1]; leg=(hipu-s.up+2)/2; s.g=gait_(leg,leg,s.up,c.get('ball',50),c.get('heel',14),c.get('stride',300),**g); s.hipx={n:s.L[n].J[0][0] for n in 'lr'}
        s.hips={'l':c['hips'][0]+PAD,'r':c['hips'][1]+PAD}; s.feet={'l':c['feet'][0]+PAD,'r':c['feet'][1]+PAD}; z_=getattr(s.g,'her',0.)*5.; s.feet={'l':s.feet['l']+z_,'r':s.feet['r']-z_}
    def legat(s,ph,n,dx,dy):
        H,K,A,p=s.g.leg(ph); y=lambda q:s.sole-q[1]+q[0]*s.k*s.to; hx=s.hips[n]+dx; r=lambda u:np.clip((H[1]-u)/H[1],0,1); wob=(1 if n=='r' else -1)*5*np.clip((A[1]-s.up)/60,0,1); X=lambda q:hx+(s.feet[n]-hx)*r(q[1])+wob*r(q[1])
        M=lambda v:np.array([v[0]*np.cos(p)-v[1]*np.sin(p),v[0]*np.sin(p)+v[1]*np.cos(p)]); toe=A+M((s.toe,-s.up)); heel=A+M((-s.heel,-s.up)); tip=toe if s.to>0 else heel; P=lambda q:np.array([X(A),y(q)]); o=[np.array([hx,y(H)+dy]),np.array([X(K),y(K)]),P(A)]; e=P(tip); e[0]+=s.L[n].J[3][0]-s.L[n].J[2][0]; v=s.L[n].J; e[1]=np.clip(e[1],o[2][1]+14,o[2][1]+(v[3][1]-v[2][1])*1.06); t=P(toe); return np.array(o+[e]),np.array([P(A),t]),A[0],p
    def draw(s,ph,shape=None,shift=(0,0)):
        "ph: moment of the step of the left leg (as seen)"
        h,w=shape or (s.h,s.w); Y,X=np.mgrid[:h,:w].astype(np.float32); X=X+shift[0]; Y=Y+shift[1]; c=s.cfg; e=c.get('ease',1.); P={'l':ph%1,'r':(ph+.5)%1}; o=np.zeros((h,w,4),np.float32)
        si=np.sin(2*np.pi*(ph-.03)); sway=-c.get('sway',5.)*si*(1+.5*getattr(s.g,'her',0.)); W_=whole_(s.g,ph); tall_=s.g.t+s.g.s; drop=-.093*tall_*np.sin(np.radians(W_['drop']))/.7 # over the foot that stands; the other hip sinks a little
        root=np.array([s.root[0]+sway*.8,s.sole-s.g.hip(ph)]); G={n:s.legat(P[n],n,sway*.8,(drop if n=='r' else -drop)*.7) for n in 'lr'}
        for n in sorted('lr',key=lambda n:G[n][2]*s.to): # who is nearer comes last
            T,S,f,p=G[n]; lift=np.clip(-f*s.to/70+.25,0,1); sh=1-c.get('dark',.14)*lift*lift*(3-2*lift)
            slim=1-c.get('slim',.30)*np.clip((-np.degrees(p)-12)/40,0,1)*(s.to>0)-.10*np.clip((T[0][1]+s.g.t+s.g.s-T[2][1])/60,0,1); XX=T[2][0]+(X-T[2][0])/(1+(slim-1)*np.clip((Y-T[2][1]+30)/45,0,1)); q=s.L[n].draw(T,XX.astype(np.float32),Y,shade=(1.,sh)); part=below(T,X,Y,.35,.6); q=lined(q,part)
            if n in s.X and p<np.radians(-10):
                v=float(np.degrees(p)<-27) if c.get('run') else np.clip((-np.degrees(p)-31)/3,0,1)
                if v>0: # the heel goes up, the sole is seen
                    b=np.clip((Y-T[2][1]-c.get('cuff',4)+2)/4,0,1)*v; q=q*(1-b)[...,None]
                z=lined(s.X[n].draw(S,X,Y,shade=sh)); o=over(o,z*(float(v) if c.get('run') else 1.))
            o=over(o,q)
        r=np.radians; g_=1 if s.to>0 else -1; a=[r(1.1*e*si),r(-e*.6*W_['tip']-.5*e*si),r(.5*e*si)]; T=[root]
        for k in range(3): T.append(T[-1]+rot(a[k])@(s.J[k+1]-s.J[k]))
        T=np.array(T); two=lambda x:np.cos(4*np.pi*(ph-x)); h_=getattr(s.g,'her',0.); hair=np.array([(2.2+1.6*h_)*e*np.sin(2*np.pi*(ph-.20-.03*h_)),(2.4+1.*h_)*e*two(.40+.03*h_)]); fold=np.array([-.9*e*si,.8*e*two(.42)])
        v=s.B.back(T,X,Y,0.); mx,my=v[...,0].astype(np.float32),v[...,1].astype(np.float32)
        for m,d in zip(s.B.loose,(hair,fold)):
            if m.any(): z=cv2.remap(m,mx-float(d[0])*.5,my-float(d[1])*.5,cv2.INTER_LINEAR); mx=mx-z*float(d[0]); my=my-z*float(d[1])
        sy=c['shoulder']+PAD; n1=c['hand']-c['shoulder']; W=[]
        for n,g in (('l',1),('r',-1)): # an arm that comes forward or goes back is seen shorter
            A,E=s.g.swing(P[n]); u=n1*(1-(.46*np.cos(A)+.54*np.cos(A+E))/(.46*np.cos(r(3))+.54*np.cos(r(3)+r(9))))-s.k*s.to*n1*(.46*np.sin(A)+.54*np.sin(A+E)); f=np.sin(A+E); x=g*(c.get('inward',9.)*max(f,0)*2-3.*max(-f,0))
            x,u=np.float32(x),np.float32(u); z=cv2.remap(s.down,mx,my,cv2.INTER_LINEAR); z=cv2.remap(s.down,mx-z*x,my+z*u,cv2.INTER_LINEAR); ax=mx-z*z*x; ay=my+z*u; A=cv2.remap(s.arms[n],ax,ay,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT); C=cv2.remap(s.armC,ax,ay,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).clip(0,255); W.append(np.dstack([C*(A/255)[...,None],A]))
        A=cv2.remap(s.B.A,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT); C=cv2.remap(s.B.C,mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).clip(0,255); o=over(o,np.dstack([C*(A/255)[...,None],A]))
        core=cv2.morphologyEx((o[...,3]>170).astype(np.uint8),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))); keep=cv2.GaussianBlur(cv2.dilate(core,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))).astype(np.float32),(0,0),.6); keep=np.where(Y>T[2][1]+70,keep,1.).astype(np.float32); o=o*keep[...,None]
        for w_ in W: o=over(o,w_)
        return lined(o,width=2.3)
if __name__=='__main__':
    from front_cfg import CFG
    a=sys.argv; S=Front(CFG[a[1]]); L=[float(x) for x in a[2].split(',')] if len(a)>2 and a[2]!='-' else range(12); show(S,L,z=float(a[3]) if len(a)>3 else .62,box=tuple(map(int,a[4].split(','))) if len(a)>4 else None,cols=int(a[5]) if len(a)>5 else 6,v=110)
