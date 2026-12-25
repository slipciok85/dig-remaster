# the whole scene as the game will draw it: arm, link, cable and carrier in their own drawing over the place
import numpy as np,cv2,pickle,sys
from poses import POSE,R,P,back
import pig3
A=pickle.load(open('arm.pkl','rb'))[5][300:408,:1280]; A=cv2.resize(A,(896,76),interpolation=cv2.INTER_AREA); AK=.7; AM=(354-300+.5)*76/108-.5 # what the game gets
def linkart():
    'the hanging piece, lying down: joint, neck, thin tube, wide sleeve, and the dark slot that it sits in'
    w,h,SS=280,56,4; y=(np.arange(h*SS)+.5)/SS-h/2; x=(np.arange(w*SS)+.5)/SS; X,Y=np.meshgrid(x,y); o=np.zeros((h*SS,w*SS,4),np.float32)
    def put(m,c): o[m]=(*c,255)
    ink=(62,52,46)
    def rod(a,b,r,tones):
        put((X>=a-1.3)&(X<=b+1.3)&(np.abs(Y)<=r+1.3),ink); t=Y/r # +1 is the left of the picture
        for lo,hi,c in tones: put((X>=a)&(X<=b)&(t>=lo)&(t<hi),c)
    grey=[(-1,-.5,(214,210,204)),(-.5,.35,(186,180,172)),(.35,1.01,(150,138,126))]
    white=[(-1,-.62,(228,226,222)),(-.62,.0,(255,254,250)),(.0,.42,(255,236,206)),(.42,.80,(240,206,164)),(.80,1.01,(216,176,134))]
    rod(4,30,10,grey); rod(30,58,8,grey)
    d=np.hypot(X-52,Y); put(d<16.3,ink); put(d<15,(176,168,158)); put((d<15)&(Y<-3),(206,200,192)); put(d<9.3,ink); put(d<8,(146,134,124))
    rod(74,82,13,grey); rod(84,160,14.5,white); rod(160,166,19,grey); rod(168,262,18.5,white); rod(262,272,21,grey); rod(222,224,18.5,[(-1,1.01,(170,150,128))])
    g=1-.35*np.clip((x-240)/28,0,1); o[...,:3]*=g[None,:,None]
    o[X>280-(1-np.clip(1-(Y/21)**2,0,1)**.5)*5]=0; a=cv2.resize(o*np.float32([1,1,1,1]),(w,h),interpolation=cv2.INTER_AREA); return a # straight colours were opaque, so this is premultiplied; return a
KX,KY=4.,4.8; W,H=448*4,960
L_=np.array([.80,-.60])
u=lambda p:np.array([(p[0]+.5)*KX,(p[1]+.5)*KY])
def seg(out,p,q,s0,s1,rig0,rig1,over0,over1,k0,k1,half=46,base=0.,mark=None,rest=0.,lift=0.):
    p,q=np.array(p,float),np.array(q,float); L=float(np.hypot(*(q-p))); d=(q-p)/L; n=np.array([-d[1],d[0]]); K=max(k0,k1)
    m=int(half*K+max(over0,over1)*K+4); x0=int(max(0,min(p[0],q[0])-m)); x1=int(min(W,max(p[0],q[0])+m)); y0=int(max(0,min(p[1],q[1])-m)); y1=int(min(H,max(p[1],q[1])+m)); SS=2
    if x1<=x0 or y1<=y0: return
    yy,xx=np.mgrid[0:(y1-y0)*SS,0:(x1-x0)*SS].astype(np.float32); X=x0+(xx+.5)/SS-p[0]; Y=y0+(yy+.5)/SS-p[1]; g=np.sign(float(n@L_)); a=X*d[0]+Y*d[1]; b=X*n[0]+Y*n[1]-lift*g
    f=np.clip(a/L,0,1); k=k0+(k1-k0)*f; a=a-k*7*(np.sqrt(1-np.minimum(1,(b/k/25)**2))-.6); f=np.clip(a/L,0,1); J=.72; r0,r1=rig0*k0*J,rig1*k1*J; t=max(1.,L-r0-r1)
    sx=np.where(a<r0,s0+a/k0/J,np.where(a>L-r1,s1-(L-a)/k1/J,s0+rig0+(a-r0)/t*((s1-rig1)-(s0+rig0)))); sy=b/k; sy=np.where((sx>556)&(sx<645),sy*1.75,sy); sy=np.where((sx>1108)&(sx<1300),sy*1.42,sy); ok=(sx>=s0-over0)&(sx<=s1+over1)&(np.abs(sy)<=half)
    r=cv2.remap(A,((sx+.5)*AK-.5).astype(np.float32),(sy*AK+AM).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT); r[~ok]=0
    al=r[...,3]/255; col=r[...,:3]/np.maximum(al,1e-3)[...,None]; tube=(sx>s0+rig0-6)&(sx<s1-rig1+6)&(np.abs(sy)<21.5); lum=col.mean(2)
    t=sy/20.5*g; a=a-(12+13*np.clip(t,-1.3,1.3) if base else 0); r[...,3][(a<0)&(base>0)]=0; al=r[...,3]/255; ink=np.clip((lum-40)/90,0,1)[...,None]; tone=(np.float32([[255,255,253],[250,226,192],[196,160,122]])*(1-rest)+np.float32([[236,238,232],[184,152,120],[150,122,94]])*rest)[np.select([t>.42+.22*rest,t>-.38-.17*rest],[0,1],2)]
    tone=tone*(1-.10*np.clip((190-lum)/60,0,1)[...,None]); col=np.where(tube[...,None],tone*ink,col*(1+.16*np.clip(t,-1,1))[...,None]*np.float32([1.05,1.,.95])*(1-rest*(1-np.float32([.86,.76,.66])*(.92+.25*np.clip(t,-1,1))[...,None])))
    if base: col=np.where((a<base)[...,None],np.where(((a>base-3)|(np.abs(a-base*.45)<1.5))[...,None],np.float32([70,56,44]),np.float32([150,124,98])*np.clip(.86+.30*t,.6,1.3)[...,None]),col)
    if mark:
        for m0,m1 in mark: z=tube&(f>m0)&(f<m1); col[z]*=np.float32([.28,.25,.86])
    r=np.dstack([col.clip(0,255)*al[...,None],al*255]).astype(np.float32); r=cv2.resize(r,(x1-x0,y1-y0),interpolation=cv2.INTER_AREA); o=out[y0:y1,x0:x1]; o[:]=r[...,:3]+o*(1-r[...,3:]/255)
LK=linkart()
def link(out,t,b):
    d=b-t; L=np.hypot(*d); d=d/L; n=np.array([-d[1],d[0]]); k=.78; x0,x1=int(min(t[0],b[0])-30),int(max(t[0],b[0])+30); y0,y1=max(0,int(min(t[1],b[1])-8)),int(max(t[1],b[1])+8); SS=2
    if y1<=y0: return
    yy,xx=np.mgrid[0:(y1-y0)*SS,0:(x1-x0)*SS].astype(np.float32); X=x0+(xx+.5)/SS-t[0]; Y=y0+(yy+.5)/SS-t[1]; a=(X*d[0]+Y*d[1])/L*280; v=(X*n[0]+Y*n[1])/k
    r=cv2.remap(LK,(a-.5).astype(np.float32),(v+28-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT); r=cv2.resize(r,(x1-x0,y1-y0),interpolation=cv2.INTER_AREA); o=out[y0:y1,x0:x1]; o[:]=r[...,:3]+o*(1-r[...,3:]/255)
def cable(out,s,e,rest=0.):
    d=e-s; L=np.hypot(*d); n=np.array([-d[1],d[0]])/L; n=n if n[0]<0 else -n; a=e-d*.08+n*15; b=e-d*.46+n*16; m=(a+b)/2+(n*L*.075+np.array([0,8]))*(1-.7*rest); t=np.linspace(0,1,40)[:,None]; Q=np.int32(((1-t)**2*a+2*t*(1-t)*m+t*t*b)*16)
    for w,cl in ((5,(16,26,38)),(2,(38,140,205))): cv2.polylines(out,[Q],False,cl,w,cv2.LINE_AA,4)
hp=np.float32([(-300,640),(0,565),(110,540),(330,512),(560,501),(735,506),(830,518),(920,530),(1060,595),(1160,680),(1230,770),(1260,1200),(-300,1200)]); hp=np.stack([(560+hp[:,0]/3.4)*1.25/5+50,(380+hp[:,1]/4.08)*1.5/6+5],1) # in pixels of the game
def hull():
    m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[np.int32(np.stack([hp[:,0]*KX,hp[:,1]*KY],1)*16)],255,cv2.LINE_AA,4); return cv2.GaussianBlur(m,(0,0),.8).astype(np.float32)[...,None]/255
def LIGHT(w,h,yaw):
    yy,xx=np.mgrid[0:h,0:w].astype(np.float32); x,y=xx/w,yy/h; k=float(np.clip((yaw-4)/11,0,1)) # only on the first part of the way
    mid=.30+.16*y+.03*np.sin(y*9); wide=.075+.03*(1-y); d=np.abs(x-mid)/wide; s=np.clip((1.25-d)/.35,0,1)*np.clip((y-.12)/.1,0,1)*np.clip((.97-y)/.1,0,1)
    g=1-.60*k*s; g*=1-.28*np.clip((y-.72)/.2,0,1); g*=1+.10*np.clip((x-.45)/.4,0,1)*k; return g[...,None].astype(np.float32)
def carrier(out,c,gain=(1,1,1)):
    'draws it, and gives the place on the roof where the arm holds it and what is in front of the arm'
    X,Y,w,h,yaw,pitch,roll=c; vw,vh=int(w*KX)+60,int(h*KY)+90; sp=[]; v=pig3.view(yaw,pitch,roll,vw*2,vh*2,.64,vw,vh,ss=2,spot=sp); f=pig3.view(yaw,pitch,roll,vw*2,vh*2,.64,vw,vh,ss=2,front=True); ys,xs=np.where(v[...,3]>90); q=np.s_[ys.min():ys.max()+1,xs.min():xs.max()+1]; tw,th=int(round(w*KX)),int(round(h*KY)); hh,ww=v[q].shape[:2]
    v,f=(cv2.resize(p[q],(tw,th),interpolation=cv2.INTER_AREA) for p in (v,f)); x=int(round(X*KX)); y=int(round(Y*KY))-th; seat=np.array([x+(sp[0][0]-xs.min())*tw/ww,y+(sp[0][1]-ys.min())*th/hh]); l=LIGHT(tw,th,yaw)*np.float32(gain)
    def put(p):
        o=out[max(y,0):y+th,x:x+tw]; p=p[max(-y,0):]; o[:]=(p[...,:3]*l[max(-y,0):]).clip(0,255)+o*(1-p[...,3:]/255)
    put(v); return seat,lambda:put(f)
def draw(bg,q,hl):
    o=bg.copy(); s,e=u(q['S']),u(q['E']); d=(s-e)/np.hypot(*(s-e)); s=s+d*24; rs=q.get('rest',0.)
    if q.get('car') is not None: seat,before=carrier(o,q['car'],GAIN(q))
    k=q['kind']; T_=np.array(q['T'],float); T_[1]+=1.2*np.clip((6-T_[1])/4,0,1) if k==1 else 0
    if k==1:
        t,bb=u(T_),u(q['B']); back_=q['T'][0]>q['E'][0]
        held=np.hypot(*(np.array(q['B'])-(q['T']+[-1.5,43])))>1.2; link(o,t-np.array([0,4.]),np.array([seat[0],seat[1]+12]) if held else bb-np.array([0,16.])); before()
        seg(o,e,t,610,1090,60,10,0,8,.80,.74,lift=1.)
    elif k==0: t=u(q['T']); 
    cable(o,s,e,rs)
    if k==0: seg(o,e,t,610,1212,60,95,0,0,.80,.66,rest=rs,lift=1.)
    if k==2: seg(o,e,e+np.array([2.,-160]),610,1090,60,10,0,8,.80,.80,lift=1.)
    seg(o,s,e,100,610,10,60,0,30,.88,.80,base=26.,rest=rs,lift=3.,mark=((.50,.515),(.535,.565),(.585,.60)))
    ch=np.abs(o-bg).max(2)>1; ch=cv2.dilate(ch.astype(np.uint8),np.ones((3,3),np.uint8))[...,None]; o=np.where(ch,cv2.GaussianBlur(o,(0,0),.75),o)
    return o*(1-hl)+bg*hl
def GAIN(q): X=q['car'][4]; return tuple(float(np.interp(X,[-14,-2,5,12,17],a)) for a in ([.93,.90,.86,.92,1.0],[.88,.84,.84,.95,1.08],[.80,.78,.84,1.0,1.16]))
if __name__=='__main__':
    b=P[back(True).clip(0,255)][:200,:448,::-1].astype(np.uint8); bg=cv2.resize(b,(W,H),interpolation=cv2.INTER_CUBIC).astype(np.float32); hl=hull(); import look5; T=[]
    for a in sys.argv[1:]:
        c,i=map(int,a.split(':')); im,m=look5.room(c,i); org=b.copy(); org[m]=im[...,::-1][m]; org=cv2.resize(org,(W,H),interpolation=cv2.INTER_NEAREST); new=draw(bg,POSE[c,i],hl).clip(0,255).astype(np.uint8); T.append(np.vstack([org[:680,320:1320],new[:680,320:1320]]))
    cv2.imwrite('/tmp/v.png',np.hstack(T))
