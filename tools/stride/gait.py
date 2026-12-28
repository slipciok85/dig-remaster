"how a man walks: joints of both legs and arms at any moment of a step, in the plane he walks in. forward, up; pixels of the paintings"
import numpy as np
def ease(x): x=np.clip(x,0,1); return x*x*(3-2*x)
def key(ph,K):
    "smooth curve through (phase, value) points, closed"
    P=np.array([k[0] for k in K]); V=np.array([k[1] for k in K]); n=len(P); P=np.concatenate([P[-2:]-1,P,P[:2]+1]); V=np.concatenate([V[-2:],V,V[:2]]); ph=ph%1; i=int(np.searchsorted(P,ph,side='right'))-1; h=P[i+1]-P[i]; t=(ph-P[i])/h
    d=lambda j:(V[j+1]-V[j])/(P[j+1]-P[j])
    def slope(j):
        a,b=d(j-1),d(j)
        return 0. if a*b<=0 else 2*a*b/(a+b)
    m0,m1=slope(i)*h,slope(i+1)*h; return (2*t**3-3*t**2+1)*V[i]+(t**3-2*t**2+t)*m0+(-2*t**3+3*t**2)*V[i+1]+(t**3-t**2)*m1
class Gait:
    def __init__(s,thigh,shin,foot_up,ball,heel,stride,**o):
        "foot_up: ankle above the ground, ball/heel: how far they lie before/behind the ankle, stride: way of two steps"
        s.t,s.s,s.up,s.ball,s.heel,s.stride=thigh,shin,foot_up,ball,heel,stride; s.mid=.22; s.bob=7.5; s.sink=2.; s.off=.62; s.lift=26.
        s.pitch=[(0,18),(.045,7),(.09,0),(.18,0),(.26,0),(.34,-4),(.42,-10),(.50,-21),(.57,-39),(.62,-54),(.68,-60),(.76,-42),(.84,-12),(.92,12),(.97,19)] # of the foot: toes up +
        s.arm=24.; s.elbow=(9.,15.); s.armc=3.; s.top=.32; s.land=-20.; s.vo=.45; s.vi=.35; s.__dict__.update(o)
    def hip(s,ph): return s.t+s.s+s.up-s.sink-s.bob+s.bob*np.cos(4*np.pi*(ph-s.top))   # height; the same for both legs
    def foot(s,ph):
        "ankle (forward from the hip, above the ground) and pitch of the foot"
        ph=ph%1; p=np.radians(key(ph,s.pitch)); f0=lambda x:s.stride*(s.mid-x)      # where the ankle would be with the foot flat
        def ground(x,p):
            if p>=0: c=np.array([f0(x)-s.heel,0.]); r=np.array([s.heel,s.up])      # turns about the heel
            else: c=np.array([f0(x)+s.ball,0.]); r=np.array([-s.ball,s.up])        # turns about the ball
            a=p; return c+np.array([r[0]*np.cos(a)-r[1]*np.sin(a),r[0]*np.sin(a)+r[1]*np.cos(a)])
        if ph<=s.off: return ground(ph,p),p
        t=(ph-s.off)/(1-s.off); e=1e-3; A=ground(s.off,np.radians(key(s.off,s.pitch))); VA=(A-ground(s.off-e,np.radians(key(s.off-e,s.pitch))))/e; B=ground(1,np.radians(key(0.,s.pitch))); B=ground(0.,np.radians(key(0.,s.pitch))); VB=(ground(e,np.radians(key(e,s.pitch)))-B)/e
        w=1-s.off; h=lambda a,b,m,n:(2*t**3-3*t**2+1)*a+(t**3-2*t**2+t)*m*w+(-2*t**3+3*t**2)*b+(t**3-t**2)*n*w
        x=h(A[0],B[0],VA[0]*.55*s.vo/.45,VB[0]*s.vi); y=h(A[1],B[1],VA[1]*s.vo,s.land)+s.lift*np.sin(np.pi*t)**2*(1-.45*t); return np.array([x,y]),p
    def leg(s,ph,dh=0.):
        "hip, knee, ankle, toe: forward and up from the ground under the hip"
        H=np.array([0,s.hip(ph)+dh]); A,p=s.foot(ph); d=A-H; r=np.hypot(*d); L=min(r,(s.t+s.s)*.9995); 
        if r>L: A=H+d/r*L; d=A-H
        c=(s.t**2+L*L-s.s**2)/(2*s.t*L); a=np.arccos(np.clip(c,-1,1)); b=np.arctan2(d[0],-d[1]); K=H+s.t*np.array([np.sin(b+a),-np.cos(b+a)]); return H,K,A,p
    def swing(s,ph):
        "arm on the side of the leg with this phase: angle of the upper arm (forward +) and bend of the elbow, which comes a little later"
        c=np.cos(2*np.pi*(ph-.02)); d=np.cos(2*np.pi*(ph-.09)); a=-s.arm*(c+.06*np.cos(4*np.pi*(ph-.05))); return np.radians(a+s.armc),np.radians(s.elbow[0]+s.elbow[1]*(.5-.5*d)**1.25)
class Run(Gait):
    """how he runs: the angles of a captured runner (mocap/cycle.py), a little wider for the longer way of a step here. The bones keep their
    lengths, the foot that stands stays where it is, in the air the leg follows the angles"""
    THIGH=[(0,33),(.07,28),(.14,12),(.21,-6),(.27,-17),(.34,-17),(.42,-6),(.50,13),(.60,33),(.70,45),(.78,47),(.86,43),(.94,37)]
    KNEE=[(0,17),(.07,36),(.14,46),(.21,36),(.27,20),(.34,34),(.42,66),(.50,91),(.58,101),(.66,96),(.76,68),(.86,34),(.94,15)]
    HIP=[(0,-15),(.06,-22),(.12,-24),(.19,-20),(.26,-14),(.33,-7),(.39,-6),(.45,-11)]     # height over straight legs, twice in a step
    UPPER=[(.02,-47),(.10,-44),(.19,-31),(.28,-11),(.36,2),(.44,10),(.52,14),(.60,9),(.69,-4),(.77,-16),(.86,-28),(.94,-41)]
    ELBOW=[(0,93),(.10,97),(.19,91),(.28,84),(.36,84),(.44,91),(.52,97),(.60,101),(.69,96),(.77,87),(.86,84),(.94,87)]
    tall=1.
    def hip(s,ph): h=(ph%.5); return s.t+s.s+s.up+s.tall*key(h*2,[(p*2,v) for p,v in s.HIP])*(s.t+s.s)/224
    def hang(s,ph):
        a=np.radians(key(ph,s.THIGH)); b=a-np.radians(key(ph,s.KNEE)); return np.array([s.t*np.sin(a)+s.s*np.sin(b),s.hip(ph)-s.t*np.cos(a)-s.s*np.cos(b)])
    def foot(s,ph):
        ph=ph%1
        if ph<=s.off: return Gait.foot(s,ph)
        p=np.radians(key(ph,s.pitch)); t=(ph-s.off)/(1-s.off); w=1-s.off; e=1e-3; G=lambda x:Gait.foot(s,x)[0]
        d0=G(s.off)-s.hang(s.off); d1=G(0.)-s.hang(1.); v0=(d0-(G(s.off-e)-s.hang(s.off-e)))/e*w; v1=(G(e)-s.hang(e)-d1)/e*w
        q=t/.5; r=(1-t)/.4; bump=lambda q,d,v:(1-q)**3*((1+3*q)*d+q*v*.12) if q<1 else 0.*d   # what the ground asks for fades away in the air
        A=s.hang(ph)+bump(q,d0,v0)+bump(r,d1,-v1); return A,p
    def swing(s,ph):
        a=key(ph,s.UPPER); return np.radians(-16+(a+16)*s.arm/31.+s.armc),np.radians(key(ph,s.ELBOW)*s.elbow[0]/90.)
import captured
def curve(v,ph): x=(ph%1)*len(v); i=int(x); t=x-i; n=len(v); return v[i%n]*(1-t)+v[(i+1)%n]*t
class Walk(Run):
    """how he walks: a captured walker (mocap/whole.py), from the hips to the fingers. The bones keep their lengths, the foot that stands stays
    where it is, and the hips are as high as his bent knees allow"""
    C=captured.WALK; her=0.     # her: a woman walks with more of her hips, stiller shoulders and lighter arms
    def __init__(s,*a,**o):
        o=dict(o); o.pop('sink',None); Gait.__init__(s,*a,**o); s.sink=0.; s.off=o.get('off',.615); s.mid=o.get('mid',.215); s.small=1.; s.full=s.stride; s.fit()
    def fit(s):
        "small: a short step, as when he sets out or stops: every angle a little nearer to standing"
        b=.10+.90*s.small; s.wide=min(1.,s.stride/(1.72*(s.t+s.s))); C=s.C; m=float(np.mean(C['thigh']))*b
        s.pitch=[(k/48,C['pitch'][k]*b*(1 if C['pitch'][k]<0 else .9)) for k in range(0,48,3)]; s.pitch=[(p,0. if .10<p<.36 else v) for p,v in s.pitch]
        s.KN=[v*b for v in C['knee']]; s.TH=[m+(v*b-m)*(.35+.65*min(1.,s.wide/max(b,s.small)**.5)) for v in C['thigh']]; h=np.zeros(48); w=np.zeros(48)
        for k in range(48):
            p=k/48
            if p>.60: continue
            A,_=Gait.foot(s,p); c=np.radians(s.KN[k]); L=np.sqrt(s.t**2+s.s**2+2*s.t*s.s*np.cos(c)); y=A[1]+np.sqrt(max(L*L-A[0]**2,1.)); g=np.interp(p,[0,.12,.46,.60],[.05,1,1,.02])
            for j in (k,(k+24)%48): h[j]+=y*g; w[j]+=g
        h/=w; f=np.fft.rfft(h); f[7:]=0; s.H=np.fft.irfft(f,48); s.H=s.H-max(0.,s.H.max()-(s.t+s.s+s.up-1.))
    def hip(s,ph): return float(curve(s.H,ph))
    def foot(s,ph):
        "in the air the boot, which is larger than a bare foot, keeps clear of the ground"
        A,p=Run.foot(s,ph); ph=ph%1
        if ph<=s.off or ph>.995: return A,p
        low=min(A[1]+s.ball*1.55*np.sin(p),A[1]-s.heel*np.sin(p))-s.up*np.cos(p); t=(ph-s.off)/(1-s.off); want=9.*np.sin(np.pi*t)**.8*s.small**.5; d=want-low
        return A+np.array([0,.5*(d+np.sqrt(d*d+9.))-1.5*(1-np.sin(np.pi*t))])*np.clip(min(t,1-t)/.12,0,1),p
    def hang(s,ph):
        a=np.radians(curve(s.TH,ph)); b=a-np.radians(curve(s.KN,ph)); return np.array([s.t*np.sin(a)+s.s*np.sin(b),s.hip(ph)-s.t*np.cos(a)-s.s*np.cos(b)])
    def swing(s,ph): return np.radians(curve(s.C['upper'],ph)*s.arm/19.*(1-.15*s.her)+s.armc),np.radians(12+(curve(s.C['elbow'],ph)*.9-12)*(.4+.6*s.small)+3.*s.her)
def body(g,ph):
    "what the trunk does at this moment of the leg: turn, sinking of its hip, turn and tilt of its shoulder, and how the back bends (low, high, head), degrees; the hand"
    C=getattr(g,'C',None) or captured.RUN; q=lambda n:curve(C[n],ph); h=getattr(g,'her',0.); return dict(pelvis=q('pelvis')*(1+.8*h),drop=q('drop')*(1+.7*h),chest=q('chest')*(1-.3*h),tip=q('tip')*(1-.45*h),bend=(q('belly')*(1-.2*h),q('belly')*.35+q('back'),(q('neck')*.5+q('skull')*.5)*(1-.6*h)-1.7*h*np.cos(4*np.pi*ph)*min(1.,getattr(g,"small",1.)+.2)),wrist=q('wrist')*(1+.5*h))
def gait_(*a,kind='',**o): return (Run if kind=='run' else Walk)(*a,**o)
if __name__=='__main__':
    g=Gait(112,112,48,48,12,400)
    for k in range(12):
        H,K,A,p=g.leg(k/12); v=(K-H,A-K); th=np.degrees(np.arctan2(v[0][0],-v[0][1])); sh=np.degrees(np.arctan2(v[1][0],-v[1][1])); print(k,'hip %.0f'%H[1],'thigh %.0f shin %.0f knee %.0f'%(th,sh,th-sh),'ankle %.0f %.0f'%tuple(A),'foot %.0f'%np.degrees(p),'arm %.0f %.0f'%tuple(np.degrees(g.swing(k/12))))
