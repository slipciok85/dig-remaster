"""where he stands in each painting of an action, when the drawing that actmap.py names lies over it: python3 actfit.py low brink maggie -> match/fit_<person>.pkl
art -> [(clip, number, mirrored, x, y, spin, how alike)]: x, y from the corner of the painting, in its pixels;  python3 actfit.py sheet person first count out.jpg"""
import sys,os,pickle,time; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2
import actmap
from acttakes import MAPS,SHORT,D_
from acts import load,art
FX,FY=1.10,1.15; Q=4; N=480; GX,GY=240,330
W=np.float32([1,1,1,1.6])
_c={}
def clip(name):
    if name not in _c:
        _c.clear(); z=np.load(D_+'out/act_%s.npz'%name); _c[name]=(z['D'],z['J'],z['box'])
    return _c[name]
def lay(d,b,m,spin=0,J=None):
    "a drawing, premultiplied, a quarter as large, its ground point at (GX, GY) of a square"
    p=d.astype(np.float32); p[...,:3]*=p[...,3:]/255; s=-1 if m else 1; A=np.float32([[s/Q,0,GX+s*b[0]/Q],[0,1/Q,GY+b[1]/Q]])
    if spin: # around the hips
        h=(J[23,:2]+J[24,:2])/2; hx,hy=GX+s*h[0]*FX/Q,GY+h[1]*FY/Q; R=cv2.getRotationMatrix2D((hx,hy),-spin,1); A=(R@np.vstack([A,[0,0,1]])).astype(np.float32)
    big=cv2.GaussianBlur(p,(0,0),1.5); return cv2.warpAffine(big,A,(N,N),flags=cv2.INTER_LINEAR)
def paint(im):
    "a painting (premultiplied), a quarter as large in pixels of the drawings, its corner at (0, 0) of a square"
    h,w=im.shape[:2]; a=cv2.GaussianBlur(im.astype(np.float32),(0,0),1.3); return cv2.warpAffine(a,np.float32([[FX/Q,0,0],[0,FY/Q,0]]),(N,N),flags=cv2.INTER_LINEAR)
def fit(o,f,air,cut=0):
    "shift of f's ground point from the corner of o, in pixels of the paintings"
    u,v=o/255*W,f/255*W; F=np.fft.rfft2(u,axes=(0,1)); G=np.fft.rfft2(v,axes=(0,1)); c=np.fft.irfft2((F*np.conj(G)).sum(2),s=(N,N)); e=(u*u).sum()+(v*v).sum(); d=1-2*c/e
    # dy, dx of f's square against o's
    ys=np.arange(N); ys=np.where(ys>100,ys-N,ys); best=d.copy()
    if not air:
        yo=np.nonzero((o[...,3]>127).any(1))[0]; yf=np.nonzero((f[...,3]>127).any(1))[0]; want=yo.max()-yf.max(); best[np.abs((ys-want+N//2)%N-N//2)>4]=9
    k=int(best.argmin()); y,x=k//N,k%N; low=float(best[y,x])
    def sub(a,b_,c_): q=a-2*b_+c_; return float(np.clip((a-c_)/(2*q),-.5,.5)) if abs(q)>1e-9 else 0.
    fy=sub(d[(y-1)%N,x],d[y,x],d[(y+1)%N,x]); fx=sub(d[y,(x-1)%N],d[y,x],d[y,(x+1)%N]); mid_=lambda q,ax:float(np.nonzero((q[...,3]>127).any(ax))[0][[0,-1]].mean()); near=lambda v,w:v+N*round((w-v)/N); yy=near(y,mid_(o,1)-mid_(f,1))+fy; xx=near(x,mid_(o,0)-mid_(f,0))+fx
    return (xx+GX)*Q/FX,(yy+GY)*Q/FY,low
def run(person):
    A,P=load(); R={}; todo={}
    for a,L in MAPS[person].items():
        for i,(c,n,f) in enumerate(L): todo.setdefault('%s_%s'%(SHORT[person],c),[]).append((a,i,n,f))
    for c in sorted(todo):
        if not os.path.exists(D_+'out/act_%s.npz'%c): print(c,'is missing'); continue
        D,J,b=clip(c)
        for a,i,n,f in todo[c]:
            if n>=len(D): print('no such drawing',a,c,n,len(D)); n=len(D)-1
            m='m' in f; air='a' in f; im=art(A,a); o=paint(im); r=[]
            def go(L):
                for sp in L: x,y,d=fit(o,lay(D[n],b,m,sp,J[n]),air); r.append((d,x,y,float(sp)))
                return min(r)
            d,x,y,sp=go(range(-80,81,8) if 's' in f else [0])
            if 's' in f: d,x,y,sp=go((sp-4,sp+4)); d,x,y,sp=go((sp-2,sp+2))
            R.setdefault(a,{})[i]=(c,n,m,x,y,sp,d)
    R={a:[v[i] for i in sorted(v)] for a,v in R.items()}; pickle.dump(R,open(D_+'match/fit_%s.pkl'%person,'wb')); print(person,len(R),'paintings; farthest:',sorted([(round(v[0][6],2),a) for a,v in R.items()])[-14:])
def sheet(person,first,count,out):
    A,P=load(); R=pickle.load(open(D_+'match/fit_%s.pkl'%person,'rb')); O=[]; L=[(a,i) for a in sorted(R) for i in range(len(R[a]))][first:first+count]; L.sort(key=lambda q:R[q[0]][q[1]][0]); T={}
    for a,i in L:
        c,n,m,x,y,sp,d=R[a][i]; D,J,b=clip(c); im=art(A,a); o=paint(im); f=lay(D[n],b,m,sp,J[n]); S=np.float32([[1,0,0],[0,1,0]]); bg=np.float32((96,104,96)); K=np.zeros((210,420,3),np.float32)+bg
        def put(q,ox,oy,k=1.):
            M=np.float32([[1,0,ox],[0,1,oy]]); r=cv2.warpAffine(q,M,(420,210),flags=cv2.INTER_LINEAR); K[:]=K*(1-r[...,3:]/255*k)+r[...,:3][...,::1]*k
        X,Y=30,30; gx,gy=x*FX/Q,y*FY/Q; put(o,X,Y); put(f,X+150+gx-GX,Y+gy-GY); put(o,X+290,Y,.55); put(f,X+290+gx-GX,Y+gy-GY,.5)
        K=np.ascontiguousarray(K.clip(0,255).astype(np.uint8)); cv2.circle(K,(int(X+gx),int(Y+gy)),2,(0,0,255),-1); cv2.circle(K,(int(X+150+gx),int(Y+gy)),2,(0,0,255),-1); cv2.putText(K,'%d %s #%d%s %.2f'%(a,c.split('_',1)[1],n,'m' if m else '',d),(4,12),0,.42,(255,255,255),1); T[(a,i)]=K
    O=[T[k] for k in sorted(T)]; O+=[np.zeros_like(O[0])]*((-len(O))%4); cv2.imwrite(out,np.vstack([np.hstack(O[k:k+4]) for k in range(0,len(O),4)])[...,::-1] if False else np.vstack([np.hstack(O[k:k+4]) for k in range(0,len(O),4)]),[1,88]); print(out,len(L))
if __name__=='__main__':
    if sys.argv[1]=='sheet': sheet(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5])
    else:
        for p in sys.argv[1:]: run(p)
