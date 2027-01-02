"""what hangs out of a helmet beside its shell (seen from behind), and the torn green edge of her hair behind the glass.  pack.py calls clean(name, D)
python3 helmetfix.py   a sheet to look at -> /tmp/hx.jpg"""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2
def shell(D):
    "from behind and a little from the side: nothing but glass beside the shell"
    a=D[0][...,3]; ys,xs=np.nonzero(a>128); ox=(xs.min()+xs.max())//2-150; oy=ys.min(); G=[cv2.cvtColor(d[...,:3],cv2.COLOR_RGB2GRAY) for d in D]; out=D.copy()
    knob=[(ox+87,oy+42),(ox+87,oy+101)]; T=[G[0][y-9:y+10,x-9:x+10].copy() for x,y in knob]; at=[np.float32(k) for k in knob]
    edge=np.float32([(78,50),(79,62),(80,74),(79,86),(78,98)])+np.float32((ox,oy)) # of the shell in the first drawing, between the two knobs
    for i,d in enumerate(out):
        for k in (0,1):
            x,y=np.round(at[k]).astype(int); x0,y0=max(0,x-26),max(0,y-26); r=cv2.matchTemplate(G[i][y0:y+27,x0:x+27],T[k],cv2.TM_CCOEFF_NORMED); _,c,_,l=cv2.minMaxLoc(r)
            if c>.55: at[k]=np.float32((x0+l[0]+9,y0+l[1]+9))
        a0,a1=np.float32(knob); b0,b1=at; u,v=a1-a0,b1-b0; z=complex(*v)/complex(*u); E=np.array([[b0[0]+(z*complex(*(q-a0))).real,b0[1]+(z*complex(*(q-a0))).imag] for q in edge],np.float32)
        # the rim itself: dark, with the white shell to the right of it
        ys_=np.arange(int(E[0,1])+3,int(E[-1,1])-2); xs_=np.interp(ys_,E[:,1],E[:,0]); part=(ys_-E[0,1])/(E[-1,1]-E[0,1]); g=G[i].astype(np.float32); best=(-1e9,0,0)
        if i: 
            for p in range(-7,5):
                for q in range(-7,5):
                    x=np.round(xs_+p+(q-p)*part).astype(int).clip(3,d.shape[1]-8); r_=np.minimum(g[ys_,x+4],g[ys_,x+5])-np.minimum(g[ys_,x],g[ys_,x+1]); v=np.clip(r_,-40,110).mean()-.8*(abs(p)+abs(q))
                    if v>best[0]: best=(v,p,q)
        t_=np.clip((E[:,1]-E[0,1])/(E[-1,1]-E[0,1]),0,1); E=E.copy(); E[:,0]+=best[1]+(best[2]-best[1])*t_
        h,w=d.shape[:2]; K=8; line=np.zeros((h,w),np.uint8); far=np.vstack([E,E[::-1]-np.float32((46,0))]); cv2.fillPoly(line,[np.round(far*16).astype(np.int32)],255,cv2.LINE_8,4); near=np.zeros((h,w),np.uint8); cv2.fillPoly(near,[np.round(np.vstack([E,E[::-1]-np.float32((13,0))])*16).astype(np.int32)],255,cv2.LINE_8,4)
        # above and below it too, as far as the knobs hide the shell
        up=np.vstack([E[:1]+np.float32((-46,-26)),E[:1]+np.float32((1,-26)),E[:1]+np.float32((1,0)),E[:1]-np.float32((46,0))]); lo=np.vstack([E[-1:]-np.float32((46,0)),E[-1:]+np.float32((1,0)),E[-1:]+np.float32((-9,22)),E[-1:]+np.float32((-46,22))])
        for q_ in (up,lo): cv2.fillPoly(line,[np.round(q_*16).astype(np.int32)],255,cv2.LINE_8,4)
        c=d[...,:3].astype(int); stuff=(((c[...,0]-c[...,2]>7)&(c[...,0]<140))|(c.max(2)<62))&(d[...,3]>40); core=cv2.morphologyEx(stuff.astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5),np.uint8)); core=cv2.dilate(core,np.ones((7,7),np.uint8))>0
        glass=(c.min(2)>150)&(line>0)&(near==0); bright=cv2.dilate((c.min(2)>150).astype(np.uint8),np.ones((3,3),np.uint8))>0; away=np.zeros((h,w),np.uint8); cv2.fillPoly(away,[np.round(np.vstack([E,E[::-1]-np.float32((9,0))])*16).astype(np.int32)],255,cv2.LINE_8,4); go=((line>0)&core&~glass&~((c[...,0]-c[...,2]>60)))|((near>0)&~bright)|(away>0); m=cv2.GaussianBlur(go.astype(np.float32),(0,0),.6)*(go|(cv2.dilate(go.astype(np.uint8),np.ones((3,3),np.uint8))>0)); m[E_side(E,h,w)]=0
        d[...,3]=(d[...,3]*(1-np.clip(m*1.3,0,1))).astype(np.uint8); ink=np.zeros((h*K//2,w*K//2),np.uint8); cv2.polylines(ink,[np.round(E*K/2*16).astype(np.int32)],False,255,int(2.2*K/2),cv2.LINE_AA,4); ink=cv2.resize(ink,(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)[...,None]/255
        d[...,:3]=(d[...,:3]*(1-ink)+np.float32((34,32,36))*ink).astype(np.uint8); d[...,3]=np.maximum(d[...,3],(ink[...,0]*255).astype(np.uint8))
    return out
def E_side(E,h,w):
    "right of the edge"
    y=np.arange(h); x=np.interp(y,E[:,1],E[:,0]); return np.arange(w)[None]>x[:,None]
def hair(D,top=150):
    "the key has bitten into the hair and left it green"
    out=D.copy()
    for d in out:
        ys=np.nonzero((d[...,3]>128).any(1))[0][0]; q=d[ys:ys+top]; c=q[...,:3].astype(int); a=q[...,3]; L=c.max(2); dark=((L<58)&(a>200)).astype(np.uint8); n,l,st,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(dark,cv2.MORPH_OPEN,np.ones((7,7),np.uint8)))
        if n<2: continue
        b=1+st[1:,4].argmax(); mass=(l==b).astype(np.uint8); reach=cv2.dilate(mass,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(27,27)))>0
        green=(a>20)&reach&(np.minimum(c[...,1],c[...,2])-c[...,0]>16)&(c[...,1]-c[...,2]>-12)&(L<190); tone=np.median(c[mass>0],0); m=cv2.GaussianBlur(green.astype(np.float32),(0,0),.7)[...,None]*(L<190)[...,None]
        q[...,:3]=(c*(1-m)+tone*m).astype(np.uint8)
        # and what is left of it in single threads and crumbs before the empty glass goes
        disc=lambda k:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)); own=(((dark>0)|green|((L<75)&(a>30)))).astype(np.uint8); n,l,st,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(own,cv2.MORPH_OPEN,disc(11))); body=(l==1+st[1:,4].argmax()) if n>1 else own>0
        body=cv2.dilate(body.astype(np.uint8),disc(3))>0; bare=cv2.dilate((a<60).astype(np.uint8),disc(13))>0; rim=cv2.dilate(((c.min(2)>140)&(a>120)).astype(np.uint8),disc(5))>0; reach=cv2.dilate(mass,disc(41))>0
        g=cv2.GaussianBlur(((own>0)&~body&bare&~rim&reach).astype(np.float32),(0,0),.5); q[...,3]=(a*(1-np.clip(g*1.3,0,1))).astype(np.uint8)
    return out
def clean(name,D):
    if name.endswith('suit_back'): return shell(D)
    if name in ('maggiesuit_slant','maggiesuit_side'): return hair(D)
    if name=='maggiesuit_turn': return np.concatenate([D[:4],hair(D[4:27]),D[27:]])
    return D
if __name__=='__main__':
    def cut(d,x,y,w=150,h=130,k=2.1):
        c=d[...,:3]+np.float32((-40,60,60))*0; al=d[...,3:]/255.; c=d[...,:3]*al+np.float32((120,125,150))*(1-al); q=c.clip(0,255).astype(np.uint8)[y:y+h,max(0,x):max(0,x)+w]; q=cv2.copyMakeBorder(q,0,h-q.shape[0],0,w-q.shape[1],cv2.BORDER_CONSTANT); return cv2.resize(q,None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC)[...,::-1]
    R=[]
    for n in ('lowsuit_back','brinksuit_back','maggiesuit_back','maggiesuit_slant','maggiesuit_side'):
        Z=np.load('/home/claude/work/drawn/out/%s.npz'%n); D=np.concatenate([Z['steer_D'],Z['does_D']])[[0,30,70,100,112,130,160]]; ys,xs=np.nonzero(D[0][...,3]>128); mid=(xs.min()+xs.max())//2; D=clean(n,D) if 'back' not in n else clean(n,np.concatenate([Z['steer_D'],Z['does_D']]))[[0,30,70,100,112,130,160]]; R.append(np.hstack([cut(d,mid-(150 if 'back' in n else 95),ys.min()) for d in D]))
    cv2.imwrite('/tmp/hx.jpg',np.vstack(R),[1,86])
