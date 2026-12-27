"moves the limbs of a wide stride so that it becomes another pose: puppet.py W N"
import numpy as np,cv2,sys,pickle,os
from scipy import ndimage as nd
from view import art,bg
from layers import split,ORDER
PAD=60
def rot(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s],[s,c]],np.float64)
FIX={'nl':38,'na':30,'fa':14}   # the hip and the shoulders are one with the body
CH={'near_arm':'na','far_arm':'fa','near_leg':'nl','far_leg':'fl'}
class Puppet:
    def __init__(s,i):
        s.i=i; s.L,J,s.lab=split(i,PAD); s.J={k:v.astype(np.float64) for k,v in J.items()}; s.h,s.w=s.lab.shape; s.root=np.array([(s.J['nl'][0][0]+s.J['fl'][0][0])/2,s.J['nl'][0][1]]); s.base=np.zeros(s.N); s.own=set()
        if i==60: # his other arm is hidden there: the one of the stride before, hanging behind the body
            L,J,_=split(55,PAD); to=np.array([190.,125.])+PAD; d=to-J['fa'][0]; s.L['far_arm']=cv2.warpAffine(L['far_arm'],np.float32([[1,0,d[0]],[0,1,d[1]]]),(s.w,s.h)); s.J['fa']=J['fa'].astype(np.float64)+d; s.base[9:12]=[-.16,-.5,.2]; s.own.add('far_arm')
        s.C={}
        for k,q in s.L.items(): # colours go on beyond the edge, only the edge itself is cut
            a=q[...,3]; ix=nd.distance_transform_edt(a<70,return_distances=False,return_indices=True); c=np.where(a[...,None]>0,q[...,:3]/np.maximum(a[...,None],1)*255,0); c=np.where((a>=70)[...,None],c,c[ix[0],ix[1]]); s.C[k]=(c.astype(np.float32),a.astype(np.float32))
    # parameters: root x y, lean, then for each chain three turns and three lengths
    N=3+4*6
    def zero(s): p=np.zeros(s.N); 
    def joints(s,p,k):
        j='na fa nl fl'.split().index(k); a=p[3+6*j:6+6*j]; l=1+p[6+6*j:9+6*j]; J=s.J[k]; M=rot(p[2]); T=[s.root+p[:2]+M@(J[0]-s.root)]; tot=p[2]
        for b in range(3): tot+=a[b]; T.append(T[-1]+l[b]*(rot(tot)@(J[b+1]-J[b])))
        return np.array(T)
    def bones(s,p,k):
        "for every bone: turn, length, joint before and after"
        j='na fa nl fl'.split().index(k); a=p[3+6*j:6+6*j]; l=1+p[6+6*j:9+6*j]; T=s.joints(p,k); J=s.J[k]; tot=p[2]; B=[]
        if k in FIX: B.append((p[2],1.,J[0],T[0],None))
        for b in range(3): tot+=a[b]; B.append((tot,l[b],J[b],T[b],(J[b+1]-J[b])/np.hypot(*(J[b+1]-J[b]))))
        return B,T
    def back(s,p,k,X,Y):
        "where in the painting a pixel of the new pose comes from"
        B,T=s.bones(p,k); q=np.stack([X,Y],-1).astype(np.float64); W=[]; first=k in FIX; D=[(T[b+1]-T[b])/np.hypot(*(T[b+1]-T[b])) for b in range(3)]
        up=rot(p[2])@np.array([0,1.]) # the hip is one with the body
        dirs=([up] if first else [])+D; at=([T[0]] if first else [])+[T[1],T[2]]; rad=([FIX[k]] if first else [])+([20,13] if k in('nl','fl') else [16,9]); rest=np.ones(X.shape); 
        for n,(c,r) in enumerate(zip(at,rad)):
            m=dirs[n]+dirs[n+1]; m/=np.hypot(*m); t=np.clip(((q-c)@m+r)/(2*r),0,1); t=t*t*(3-2*t); W.append(rest*(1-t)); rest=rest*t
        W.append(rest); o=np.zeros(q.shape)
        for (a,l,j,t,d),w in zip(B,W):
            v=(q-t)@rot(a)   # = R^-1 (q-t)
            if d is not None and l!=1: v=v+((v@d)*(1/l-1))[...,None]*d
            o+=w[...,None]*(v+j)
        return o
    def draw(s,p,only=None,shape=None,shift=(0,0)):
        h,w=shape or (s.h,s.w); Y,X=np.mgrid[:h,:w].astype(np.float32); X=X+shift[0]; Y=Y+shift[1]; out=np.zeros((h,w,4),np.float32)
        for name in ORDER:
            if only and name not in only: continue
            if name=='torso': v=(np.stack([X,Y],-1)-(s.root+p[:2]))@rot(p[2])+s.root
            else: v=s.back(p,CH[name],X,Y)
            mx,my=v[...,0].astype(np.float32),v[...,1].astype(np.float32); c,a_=s.C[name]; a_=cv2.remap(a_,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT); c=cv2.remap(c,mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).clip(0,255); q=np.dstack([c*(a_/255)[...,None],a_]); out=q+out*(1-q[...,3:]/255)
        return out
PAL={1:[(225,140,110),(205,110,80),(170,90,70)],2:[(205,85,8),(160,60,5),(120,42,2)],3:[(28,26,68),(18,22,48),(40,40,95)],4:[(140,145,165),(110,120,150),(75,95,140)],5:[(62,32,22),(190,140,60),(20,18,26),(120,125,140)],6:[(8,4,4)],8:[(235,235,240)]}
def classes(q):
    a=q[...,3]>140; c=np.where(q[...,3:]>0,q[...,:3]/np.maximum(q[...,3:],1)*255,0); D=[];K=[]
    for k,l in PAL.items():
        for u in l: D.append(((c-np.array(u))**2).sum(-1)); K.append(k)
    o=np.array(K)[np.argmin(D,0)]; o[~a]=0; h=len(q); y=np.mgrid[:q.shape[0],:q.shape[1]][0]; lo=np.where(a.any(1))[0]; o[(o==3)&(y>lo[0]+(lo[-1]-lo[0])*.82)]=7; o[(o==5)&(y>lo[0]+(lo[-1]-lo[0])*.25)]=6; return o
def fit(P,n,off,tries=14,seed=0,log=True):
    "off: where the painting N lies in the frame of W (without the border)"
    q=np.pad(art(n),((PAD,PAD),(PAD,PAD),(0,0))); H,W=q.shape[:2]; cn=classes(q); rg=np.random.default_rng(seed)
    dt={k:cv2.distanceTransform((cn!=k).astype(np.uint8),cv2.DIST_L2,3) if (cn==k).any() else np.full((H,W),60,np.float32) for k in (1,2,3,4,7)}
    ptsN={k:np.stack(np.where(cn==k)[::-1],-1)[::23] for k in (1,2,3,4,7)}
    cw=classes(np.sum([0],0) if False else np.pad(art(P.i),((PAD,PAD),(PAD,PAD),(0,0)))); S={}
    for z,name in enumerate(ORDER,1):
        for k in (1,2,3,4,7):
            m=np.stack(np.where(classes(P.L[name])==k if name in P.own else (P.lab==z)&(cw==k))[::-1],-1)
            if len(m)>40: S[name,k]=m[rg.choice(len(m),min(len(m),260),replace=False)].astype(np.float64)
    def fwd(p,name,X):
        if name=='torso': return (X-P.root)@rot(p[2]).T+P.root+p[:2]
        k=CH[name]; B,T=P.bones(p,k); J=P.J[k]; first=k in FIX; D=[(J[b+1]-J[b])/np.hypot(*(J[b+1]-J[b])) for b in range(3)]; dirs=([np.array([0,1.])] if first else [])+D; at=([J[0]] if first else [])+[J[1],J[2]]; rad=([FIX[k]] if first else [])+([20,13] if k in('nl','fl') else [16,9]); rest=np.ones(len(X)); W_=[]
        for i,(c,r) in enumerate(zip(at,rad)):
            m=dirs[i]+dirs[i+1]; m=m/np.hypot(*m); t=np.clip(((X-c)@m+r)/(2*r),0,1); t=t*t*(3-2*t); W_.append(rest*(1-t)); rest=rest*t
        W_.append(rest); o=np.zeros(X.shape)
        for (a,l,j,t,d),w in zip(B,W_):
            v=X-j
            if d is not None: v=v+((v@d)*(l-1))[:,None]*d
            o+=w[:,None]*(v@rot(a).T+t)
        return o
    ox,oy=off
    def cost(p):
        c=0; back={k:[] for k in ptsN}
        for (name,k),X in S.items():
            u=fwd(p,name,X)-(ox,oy); xi=np.clip(np.round(u[:,0]).astype(int),0,W-1); yi=np.clip(np.round(u[:,1]).astype(int),0,H-1); out=np.maximum(np.abs(u[:,0]-xi),np.abs(u[:,1]-yi)); d=np.minimum(dt[k][yi,xi]+out,45); c+=(d**1.5).mean()*{'torso':1.2,'near_arm':1,'far_arm':.7,'near_leg':1.2,'far_leg':1.0}[name]; back[k].append(np.stack([xi,yi],-1))
        for k,X in ptsN.items():
            if len(X)<8 or not back[k]: continue
            m=np.ones((H//2+1,W//2+1),np.uint8); b=np.vstack(back[k])//2; m[b[:,1],b[:,0]]=0; d=cv2.distanceTransform(m,cv2.DIST_L2,3)[X[:,1]//2,X[:,0]//2]*2; c+=(np.minimum(np.maximum(d-7,0),45)**1.5).mean()*1.0
        gap=P.joints(p,'fl')[2][0]-P.joints(p,'nl')[2][0]; c+=max(0,14-gap)*2.5 # the feet do not pass one another
        return c+ ((p-P.base)[3:]**2*np.tile([.6,.6,1.5,60,60,120],4)).sum()+p[2]**2*40
    best=None
    for t in range(tries):
        p=P.base.copy()
        if t:
            p[3:6]=rg.normal(0,.25,3)*[1,1,.3]; p[9:12]+=rg.normal(0,.35,3)*[1,1,.3]; g=rg.uniform(-.1,1); p[15]=-g*.45+rg.normal(0,.12); p[16]=rg.normal(0,.2); p[17]=rg.normal(0,.2); p[21]=g*.45+rg.normal(0,.12); p[22]=rg.normal(0,.2); p[23]=rg.normal(0,.3)
        c=cost(p); sg=np.concatenate([[6,6,.05],np.tile([.18,.18,.12,.04,.04,.03],4)])
        for it in range(1500 if t<tries else 3000):
            z=p.copy(); idx=rg.choice(P.N,rg.integers(1,4),replace=False); z[idx]+=rg.normal(0,1,len(idx))*sg[idx]; z[2]=np.clip(z[2],-.12,.12)
            for j in range(4): z[6+6*j:9+6*j]=np.clip(z[6+6*j:9+6*j],-.2,.2)
            v=cost(z)
            if v<c: p,c=z,v
            elif it%50==49: sg*=.93
        if best is None or c<best[0]: best=(c,p); log and print('  try',t,round(c,2),flush=True)
    c,p=best; sg=np.concatenate([[1.5,1.5,.01],np.tile([.04,.04,.03,.01,.01,.01],4)])
    for it in range(4000):
        z=p.copy(); idx=rg.choice(P.N,rg.integers(1,4),replace=False); z[idx]+=rg.normal(0,1,len(idx))*sg[idx]
        for j in range(4): z[6+6*j:9+6*j]=np.clip(z[6+6*j:9+6*j],-.2,.2)
        v=cost(z)
        if v<c: p,c=z,v
        elif it%200==199: sg*=.9
    return c,p
if __name__=='__main__':
    w,n=int(sys.argv[1]),int(sys.argv[2]); off=tuple(map(float,sys.argv[3:5])); P=Puppet(w); import time; t=time.time(); c,p=fit(P,n,off,tries=int(sys.argv[5]) if len(sys.argv)>5 else 6); print('cost',round(c,2),round(time.time()-t),'s'); np.set_printoptions(precision=2,suppress=True); print(p)
    os.makedirs('fits',exist_ok=True); pickle.dump((off,c,p),open(f'fits/{w}_{n}.pkl','wb'))
    q=np.pad(art(n),((PAD,PAD),(PAD,PAD),(0,0))); s=(max(P.h,q.shape[0]),max(P.w,q.shape[1])); r=[bg(np.pad(q,((0,s[0]-q.shape[0]),(0,s[1]-q.shape[1]),(0,0))))]+[bg(P.draw(P.base+(p-P.base)*f,shape=s,shift=(off[0]*f,off[1]*f))) for f in (1,.75,.5,.25,0)]; cv2.imwrite(f'/tmp/p_{w}_{n}.jpg',cv2.resize(np.hstack(r)[...,::-1],None,fx=.62,fy=.62,interpolation=cv2.INTER_AREA))
