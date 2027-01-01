"""the film in which he holds a magenta ball -> the same with a crystal of our own, painted in magenta as well: green would be taken for what lies behind him. canon.py turns it green
python3 gem.py: eleven/act_low_slant25.mp4 -> eleven/act_low_gem25.mp4"""
import sys; sys.path[:0]=['/home/claude/work/drawn']
import key,cv2,numpy as np
from tool import D,green,ink,write,GREEN
from pole import magenta,skin
from scipy.ndimage import gaussian_filter1d as gf
R=23.5; INK=np.float32((16,13,18))
DARK,MID,LIGHT,HIGH=[np.float32(q) for q in ((26,122,64),(58,196,104),(140,246,168),(222,255,230))]
code=lambda c:np.float32((c[1],c[0],c[1])) # canon.py reads it the other way round
def crystal(shape,c,turn,r=R):
    "premultiplied r g b a. c: its middle, turn: how far it leans to the right, in degrees"
    S=4; x0,y0=int(c[0])-52,int(c[1])-52; h=w=104; t=np.radians(turn); a=np.array([np.sin(t),-np.cos(t)]); n=np.array([np.cos(t),np.sin(t)]); W,B,L=1.06*r,.60*r,1.44*r; p=np.array(c)-(x0,y0); at=lambda Q:np.round((p+np.outer([q[0] for q in Q],a)+np.outer([q[1] for q in Q],n))*S*16).astype(np.int32)
    C=np.zeros((h*S,w*S,3),np.float32)+INK; hull=[(L,.10*W),(B,W),(-B,W),(-L,-.06*W),(-B,-W),(B,-W)]
    def fill(Q): m=np.zeros((h*S,w*S),np.uint8); cv2.fillPoly(m,[at(Q)],255,cv2.LINE_AA,4); return m.astype(np.float32)/255
    e1,e2=-.36*W,.44*W; tip,low=(L,.10*W),(-L,-.06*W)
    faces=[([tip,(B,-W),(B*.82,e1)],MID),([tip,(B*.82,e1),(B*.86,e2)],HIGH),([tip,(B*.86,e2),(B,W)],LIGHT),([(B,-W),(B*.82,e1),(-B*.84,e1),(-B,-W)],DARK*.45+MID*.55),([(B*.82,e1),(B*.86,e2),(-B*.80,e2),(-B*.84,e1)],LIGHT*.55+MID*.45),([(B*.86,e2),(B,W),(-B,W),(-B*.80,e2)],MID),([low,(-B,-W),(-B*.84,e1)],DARK*.9),([low,(-B*.84,e1),(-B*.80,e2)],MID*.75+DARK*.25),([low,(-B*.80,e2),(-B,W)],DARK)]
    for Q,c_ in faces: m=fill(Q)[...,None]; C=C*(1-m)+code(c_)*m
    for Q in ([(B*.62,e1+.16*W),(B*.62,e1+.34*W),(-B*.30,e1+.30*W),(-B*.30,e1+.16*W)],): m=fill(Q)[...,None]; C=C*(1-m)+code(HIGH)*m
    line=np.zeros((h*S,w*S),np.uint8)
    for u,v in (((B*.82,e1),(-B*.84,e1)),((B*.86,e2),(-B*.80,e2)),((B*.82,e1),(B*.86,e2)),((-B*.84,e1),(-B*.80,e2))): q=at([u,v]); cv2.line(line,tuple(map(int,q[0])),tuple(map(int,q[1])),255,3,cv2.LINE_AA,4)
    k=(line/255.*.55)[...,None]; C=C*(1-k)+code(DARK*.6)*k
    m=fill(hull); K=lambda q:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*q+1,2*q+1)); out=cv2.dilate(m,K(6)); i=cv2.erode(m,K(3))[...,None]; C=C*i+INK*(1-i); o=np.zeros(shape+(4,),np.float32); s=np.dstack([cv2.resize(C*out[...,None],(w,h),interpolation=cv2.INTER_AREA),cv2.resize(out,(w,h),interpolation=cv2.INTER_AREA)*255]); X0,Y0,X1,Y1=max(0,x0),max(0,y0),min(shape[1],x0+w),min(shape[0],y0+h); o[Y0:Y1,X0:X1]=s[Y0-y0:Y1-y0,X0-x0:X1-x0]; return o
def balls(a,man):
    m=magenta(a,60); m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0; m[:,:max(0,512*man-6)]=False; m[:,512*(man+1)-6:]=False; n,l,s,c=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8); m=np.isin(l,[k for k in range(1,n) if s[k,4]>14])
    return m
def middle(m,near=None):
    "the ball has always the same size: where it lies if only a part of it is seen"
    ys,xs=np.nonzero(m); 
    if len(xs)>.86*np.pi*R*R: return (xs.min()+xs.max())/2.,(ys.min()+ys.max())/2.
    best=(-1e9,None); X=xs.astype(float); Y=ys.astype(float); cx,cy=X.mean(),Y.mean()
    for dx in np.arange(-24,25,2):
        for dy in np.arange(-24,25,2):
            x,y=cx+dx,cy+dy; d=np.hypot(X-x,Y-y); inn=(d<R).sum(); s=inn-4*(d>=R).sum()-.012*len(X)*(np.hypot(dx,dy)*.25)
            if near is not None: s-=.02*len(X)*np.hypot(x-near[0],y-near[1])*.15
            if s>best[0]: best=(s,(x,y))
    return best[1]
TURN={0:[(0,64),(14,64),(26,58),(33,14),(76,14),(84,36),(90,58),(124,58)],1:[(0,30),(20,22),(30,-10),(84,-10),(92,20),(124,20)],2:[(0,60),(40,60),(50,16),(66,16),(76,60),(124,60)]}
def gems(F):
    n=len(F); P=np.full((n,3,2),np.nan); M={}
    for j in range(3):
        last=None
        for i in range(0,n,1):
            m=balls(F[i],j)
            if m.sum()<40: last=None; continue
            last=middle(m,last); P[i,j]=last; M[i,j]=m
    out=[]
    for i,a in enumerate(F):
        o=a.copy(); y,x=np.mgrid[:a.shape[0],:a.shape[1]].astype(np.float32)
        for j in range(3):
            if np.isnan(P[i,j,0]): continue
            c=P[i,j]; m=M[i,j]; d=np.hypot(x-c[0],y-c[1]); th=np.arctan2(y-c[1],x-c[0]); f=o.astype(int); pink=(np.minimum(f[...,0],f[...,2])-f[...,1]>8)&(d<R+9)
            # which part of its edge is seen
            A=np.linspace(-np.pi,np.pi,72,endpoint=False); rim=np.zeros(72)
            for q in (.62,.72,.82): X=np.clip((c[0]+q*R*np.cos(A)).round().astype(int),0,a.shape[1]-1); Y=np.clip((c[1]+q*R*np.sin(A)).round().astype(int),0,a.shape[0]-1); rim+=m[Y,X]/3.
            rim=gf(rim,2.2,mode='wrap'); seen=rim[((th+np.pi)/(2*np.pi)*72).astype(int)%72]>.5
            inside=cv2.dilate(m.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))>0; hand=skin(a)&~pink; n_,l_,s_,_=cv2.connectedComponentsWithStats(hand.astype(np.uint8),connectivity=4); hand=np.isin(l_,[k for k in range(1,n_) if s_[k,4]>70]); hand=cv2.morphologyEx(hand.astype(np.uint8),cv2.MORPH_OPEN,np.ones((4,4),np.uint8))>0; inside&=~hand
            free=(inside&(d<R+5))|(seen&(d>=R-3)); turn=np.interp(i,*zip(*TURN[j])); s=crystal(a.shape[:2],c,turn); soft=cv2.GaussianBlur(free.astype(np.float32),(0,0),.6); al=(s[...,3]/255*soft)[...,None]
            # what is left of the ball around it goes: the colour of what is beside it
            left=(pink|(inside&~hand))&(al[...,0]<.98); z=o.copy()
            if left.any():
                g=green(a)&(d>R+4); near_g=cv2.dilate(g.astype(np.uint8),np.ones((9,9),np.uint8))>0; w=left.astype(np.uint8)*255; box=slice(max(0,int(c[1])-44),int(c[1])+44),slice(max(0,int(c[0])-44),int(c[0])+44); z[box]=cv2.inpaint(o[box],w[box],3,cv2.INPAINT_TELEA); z[left&near_g&~hand]=GREEN
            o=(z.astype(np.float32)*(1-al)+s[...,:3]*soft[...,None]).clip(0,255).astype(np.uint8)
        out.append(o)
    return out
if __name__=='__main__': write('act_low_gem25',gems(key.frames(D+'eleven/act_low_slant25.mp4')))
