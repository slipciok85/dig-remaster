"A jointed figure made of a painting: every limb is one layer that bends at its joints. Poses come from the way a man walks (gait.py)."
import sys; sys.path[:0]=['/home/claude/work/gait','/home/claude/work/turn']
import numpy as np,cv2
from scipy import ndimage as nd
from view import art as art_,arts as arts_,bg
import pickle as _pk,os as _os,zlib as _z
_F=_pk.load(open('/home/claude/work/stride/faces.pkl','rb')) if _os.path.exists('/home/claude/work/stride/faces.pkl') else {}
_M={}
def states(i):
    "all states of painting i (eyes, mouth) with the one head of this person: see faces.py; and in profile who goes to the side: see profile.py"
    if i in(51,115,184):
        if i not in _M: import profile_heads as pf; _M[i]=pf.made(i,states0)
        return _M[i]
    return states0(i)
def states0(i):
    return [np.frombuffer(_z.decompress(b),np.uint8).reshape(sh) for sh,b in _F[i]] if i in _F else arts_()[i][1]
_S={}
def swapped(i,k=0):
    if i not in _S: _S[i]=states(i)
    return _S[i][k].astype(np.float32)
def art(i): return swapped(i)
PAD=90
def rot(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s],[s,c]],np.float64)
def poly(P,shape): m=np.zeros(shape,np.uint8); cv2.fillPoly(m,[np.round(np.array(P,np.float64)*16).astype(np.int32)],255,cv2.LINE_AA,4); return m
def plain(q): return np.where(q[...,3:]>0,q[...,:3]/np.maximum(q[...,3:],1)*255,0).astype(np.float32)
def even(a): "a cut edge is as soft as a painted one"; return cv2.GaussianBlur(np.clip((cv2.GaussianBlur((a>127).astype(np.float32),(0,0),1.6)-.5)*3.2+.5,0,1),(0,0),.7)*255
class Limb:
    "layer: premultiplied RGBA; J: joints in it; fix: how far the first joint is one with the body (None: not at all); soft: how round it bends at the joints"
    def __init__(s,q,J,fix=None,soft=(22,12),tone=(1,1,1)):
        a=q[...,3].astype(np.float32); ix=nd.distance_transform_edt(a<200,return_distances=False,return_indices=True); c=plain(q); c=c[ix[0],ix[1]]; s.C=(c*np.float32(tone)).astype(np.float32); s.A=even(a); s.J=np.array(J,np.float64); s.fix=fix; s.soft=soft
    fat=None # how much wider each bone is than painted
    def back(s,T,X,Y,body):
        "where in the layer a pixel of the new pose comes from. T: joints now, body: (turn, joint of the body's own movement)"
        J=s.J; T=np.asarray(T,np.float64); n=len(J)-1; D=[]; B=[]
        if s.fix: B.append((body,1.,J[0],T[0],None)); D.append(rot(body)@np.array([0,1.]))
        for b in range(n):
            u=J[b+1]-J[b]; v=T[b+1]-T[b]; lu,lv=np.hypot(*u),max(np.hypot(*v),1e-3); a=np.arctan2(v[1],v[0])-np.arctan2(u[1],u[0]); B.append((a,lv/lu,J[b],T[b],u/lu)); D.append(v/lv)
        q=np.stack([X,Y],-1).astype(np.float64); at=([T[0]] if s.fix else [])+[T[b] for b in range(1,n)]; rad=([s.fix] if s.fix else [])+list(s.soft)[:n-1]; rest=np.ones(X.shape); W=[]
        for k,(c,r) in enumerate(zip(at,rad)):
            m=D[k]+D[k+1]; m=m/max(np.hypot(*m),1e-6); t=np.clip(((q-c)@m+r)/(2*r),0,1); t=t*t*(3-2*t); W.append(rest*(1-t)); rest=rest*t
        W.append(rest); o=np.zeros(q.shape); kb=-1 if s.fix else 0
        for (a,l,j,t,d),w in zip(B,W):
            v=(q-t)@rot(a)
            if d is not None and abs(l-1)>1e-4: v=v+((v@d)*(1/l-1))[...,None]*d
            f=s.fat[kb] if s.fat and kb>=0 else 1.; kb+=1
            if f!=1. and d is not None: n_=np.array([-d[1],d[0]]); v=v+((v@n_)*(1/f-1))[...,None]*n_
            o+=w[...,None]*(v+j)
        return o
    def draw(s,T,X,Y,body=0.,shade=1.):
        v=s.back(T,X,Y,body); mx,my=v[...,0].astype(np.float32),v[...,1].astype(np.float32); a=cv2.remap(s.A,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT); c=cv2.remap(s.C,mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).clip(0,255)
        if isinstance(shade,tuple): k=np.clip((my-s.J[0][1]-15)/110,0,1); k=k*k*(3-2*k); c=c*(shade[0]+(shade[1]-shade[0])*k)[...,None].astype(np.float32) # at the hips both legs are as bright as each other
        else: c=c*np.float32(shade)
        return np.dstack([c*(a/255)[...,None],a])
class Rigid:
    def __init__(s,q,root,hard=False): s.C=plain(q); a=q[...,3].astype(np.float32); ix=nd.distance_transform_edt(a<200,return_distances=False,return_indices=True); s.C=s.C[ix[0],ix[1]]; s.A=even(a) if hard else a; s.root=np.array(root,np.float64)
    def draw(s,at,turn,X,Y,shade=1.):
        v=(np.stack([X,Y],-1)-np.asarray(at))@rot(turn)+s.root; mx,my=v[...,0].astype(np.float32),v[...,1].astype(np.float32); a=cv2.remap(s.A,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT); c=cv2.remap(s.C,mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).clip(0,255)*np.float32(shade); return np.dstack([c*(a/255)[...,None],a])
def over(o,q): return q+o*(1-q[...,3:]/255)
def cut(q,m): return q*(m[...,None].astype(np.float32)/255)

def smoothfill(q,m,sigma=7,dark=95):
    "colours of the cloth around go on where m is; lines and folds next to it are not taken"
    c=plain(q); a=q[...,3]>200; m=m&a; good=a&~cv2.dilate(m.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)&(c.sum(2)>dark); w=good.astype(np.float32); o=c.copy(); left=m.copy()
    n=cv2.GaussianBlur(c*w[...,None],(0,0),sigma); d=cv2.GaussianBlur(w,(0,0),sigma); big=cv2.GaussianBlur(c*w[...,None],(0,0),sigma*3)/np.maximum(cv2.GaussianBlur(w,(0,0),sigma*3),1e-5)[...,None]; k=np.clip(d*12,0,1)[...,None]; f=(n/np.maximum(d,1e-5)[...,None])*k+big*(1-k); s=cv2.GaussianBlur(m.astype(np.float32),(0,0),1.2)[...,None]; s=np.where(m[...,None],np.maximum(s,.0)+(1-s)*1.0,0); o=np.where(m[...,None],f,c); return np.dstack([o*(q[...,3:]/255),q[...,3]]).astype(np.float32)
def outlined(q,width=3.2,ink=(8,6,12),where=None):
    "a dark line along the edge of a layer, as thick as the painter's"
    a=q[...,3]; d=cv2.distanceTransform((a>127).astype(np.uint8),cv2.DIST_L2,5); k=np.clip((width+.8-d)/1.6,0,1)*(a>0); 
    if where is not None: k=k*cv2.GaussianBlur(where.astype(np.float32),(0,0),2)
    c=plain(q); c=c*(1-k[...,None])+np.float32(ink)*k[...,None]; return np.dstack([c*(a/255)[...,None],a]).astype(np.float32)

def spline(P,n=12,closed=False):
    P=np.array(P,np.float64); Q=np.vstack([P[-1:],P,P[:2]]) if closed else np.vstack([2*P[:1]-P[1:2],P,2*P[-1:]-P[-2:-1]]); o=[]
    for i in range(1,len(Q)-2):
        a,b,c,d=Q[i-1:i+3]
        for t in np.arange(n)/n: o.append(.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3))
    if not closed: o.append(P[-1])
    return np.array(o)
def mask(P,shape): # smooth edge
    k=4; m=np.zeros((shape[0]*k,shape[1]*k),np.uint8); cv2.fillPoly(m,[np.round((np.array(P)+.5)*k-.5).astype(np.int32)],255); return cv2.resize(m,(shape[1],shape[0]),interpolation=cv2.INTER_AREA)
def cloth(q,shape_,colour,line=3.2,ink=(8,6,12),lineless=None,tol=60,sigma=6,own=None):
    "a piece of cloth with the outline shape_: its colours come from the painting, lines and strangers are smoothed away, and the edge gets a line. lineless: where it gets none"
    m=mask(shape_,q.shape[:2]); c=plain(q); col=np.float32(colour); ok=(q[...,3]>200)&(np.abs(c-col).max(2)<tol); ok=cv2.erode(ok.astype(np.uint8),np.ones((5,5),np.uint8)); ok=ok if own is None else (ok|own).astype(np.uint8); w=ok.astype(np.float32); d=cv2.GaussianBlur(w,(0,0),sigma); n=cv2.GaussianBlur(c*w[...,None],(0,0),sigma); k=np.clip(d*8,0,1)[...,None]; f=n/np.maximum(d,1e-5)[...,None]*k+col*(1-k); g=np.clip(cv2.GaussianBlur(w,(0,0),1.5)*2-1,0,1)[...,None]; f=np.where(ok[...,None]>0,c*g+f*(1-g),f)
    e=np.zeros(q.shape[:2],np.float32); D=cv2.distanceTransform((m>127).astype(np.uint8),cv2.DIST_L2,5); e=np.clip((line+.8-D)/1.6,0,1)
    if lineless is not None: e=e*(1-GBl(mask(lineless,q.shape[:2]),1.5))
    f=f*(1-e[...,None])+np.float32(ink)*e[...,None]; a=m.astype(np.float32); return np.dstack([f*(a/255)[...,None],a]).astype(np.float32)
def GBl(m,s): return cv2.GaussianBlur(m.astype(np.float32)/255,(0,0),s)
