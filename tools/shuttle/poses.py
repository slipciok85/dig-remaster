# all pictures of both animations -> joints and carrier, smooth over time; written for the game and for a look
import numpy as np,pickle,cv2
from fit4 import R,clean,back,P
import fit5
def smooth(V,s=1.3):
    V=np.array(V,float); n=len(V); t=np.arange(n); O=V.copy()
    for c in range(V.shape[1]):
        a=V[:,c]; med=np.array([np.median(a[max(0,k-2):k+3]) for k in range(n)]); b=np.where(abs(a-med)>2.5,med,a); w=np.exp(-.5*(t[:,None]-t[None])**2/s**2)
        # a line through the neighbours, so that the ends stay where they are
        for k in range(n): W=w[k]; A=np.stack([np.ones(n),t-k],1); M=(A*W[:,None]); O[k,c]=np.linalg.solve(A.T@M+1e-9*np.eye(2),M.T@b)[0]
    return O
f4=pickle.load(open('fit4.pkl','rb')); f5=pickle.load(open('fit5.pkl','rb')); b=back(True)
POSE={}
v=smooth([v for i,v,f in f4])
for (i,_,_),q in zip(f4,v): POSE[4,i]=dict(S=(257.,132.),E=q[:2],T=q[2:4],kind=0)
# carrier, measured
box=[]
for i in range(0,74):
    m,col=clean(5,i,b); v=f5[i][1]; t=max(int(v[3])+16,18); m=m.copy(); m[:t]=0; m[int(v[7])+27:]=0
    m[:,int(min(v[0],258)-4):]=0; m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,2),np.uint8)); ys,xs=np.where(m)
    box.append((np.percentile(xs,.3) if len(xs) else 0,np.percentile(ys,99.5) if len(ys) else 0))
box=np.array(box)
if __name__=='__main__': print(np.round(box[::4],1).tolist())
I=lambda i,k,v:float(np.interp(i,k,v))
n5=len(f5); E=[]; T=[]; S=[]
for i,v,f in f5:
    if i<74: e,t,s=v[:2],v[2:4],v[8]
    elif i<128: e,t,s=v[:2],(np.nan,np.nan),v[2]
    else: e,t,s=v[:2],v[2:4],v[4]
    if 126<=i<136: e=np.array([I(i,[126,131,136],[258.7,250.5,242.3]),I(i,[126,131,136],[6.5,12.5,21.5])])
    if 126<=i<148: k=[126,130,134,138,141,144,147]; t=np.array([I(i,k,[230,216,203,192,188,186,182.5]),I(i,k,[-16,-12,-5,4,13,20.5,27])])
    E.append(e); T.append(t); S.append(s)
E=smooth(E); T=np.array(T,float); T[128:]=smooth(T[128:]); T[126:128]=T[128]; T[:62]=smooth(T[:62]); S=smooth(np.clip(np.array(S)[:,None],256,259.5),4)[:,0]
x0=smooth(box[:60,:1]-3.2)[:,0]; y1=smooth(box[:60,1:]+1)[:,0]
CAR=[]
for i in range(n5):
    p=dict(S=(S[i],132.),E=E[i],T=T[i])
    if True:
        j=min(i,59); w=I(i,[0,16,34,60],[81.6,84,81,80.5]); h=I(i,[0,16,34,60],[21.5,23,23.2,23.2]); X=x0[j] if i<56 else I(i,[56,60],[x0[56],240]); Y=y1[j]+I(i,[0,20,50],[0,0,2.8]) if i<56 else I(i,[56,60],[y1[56]+2.8,65])
        p['car']=(X,Y,w,h,I(i,[0,16,34,60],[17,12,5,-14]),I(i,[0,16,34,60],[-13,-14,-14,-14]),I(i,[0,16,34,60],[.3,.8,.8,1.5])) # left, bottom, size, turned by
    if i<76:
        bx=X+w*I(i,[0,34,60,64,68,72,76],[.59,.58,.51,.48,.445,.42,.40]); by=(Y-I(i,[0,16,34,60],[17,14.4,14.8,17])) if i<60 else I(i,[60,64,68,70,72,74,76],[48,45,39,36,32,24,10])
        p['B']=(bx,by)
        if i>=62: p['T']=np.array([bx+1.5,by-43])
        p['kind']=1
    elif i<126: p['kind']=2
    else: p['kind']=0
    POSE[5,i]=p
if __name__=='__main__':
    for i in range(0,n5,9): print(i,{k:(np.round(v,1).tolist() if k!='kind' else v) for k,v in POSE[5,i].items()})

# At rest the arm lies on the rail, a little further away and with its foot behind the hull. It comes nearer while it rises.
for (c,i),p in POSE.items():
    a=0. if c==4 and i==0 else 1-min(1,(i-1)/24) if c==4 else max(0.,min(1.,(i-150)/14)); a=a*a*(3-2*a); s=np.array(p['S'],float); p['S']=tuple(s*(1-a)+np.array([253.3,130.4])*a); p['thick']=1.
    r=1. if c==4 and i==0 else 1-np.clip((i-3)/22,0,1) if c==4 else np.clip((i-148)/18,0,1); p['rest']=float(r*r*(3-2*r)) # how much of it lies in the shade of the wall
