"the drawings between two poses that are close to one another: near.py list.txt [part of] [parts]   (list: i j flip dx dy ... = where j lies in the frame of i, in pixels of the paintings). Into net/i_j_f.pkl: dx, dy, four drawings, how bad each is"
import sys,os,numpy as np,cv2,pickle,time,zlib; ARGS=sys.argv[1:]; sys.argv=sys.argv[:1]
sys.path[:0]=['/home/claude/work/fig','/home/claude/work/py','/home/claude/work/gait']
from view import art,bg
import film,mid
from mids import ground,comp,key
bgr=lambda q:np.ascontiguousarray(q[...,[2,1,0,3]].astype(np.float32)); RIM=24; FLOW=[]
def small(q): h,w=q.shape[:2]; q=q[:h//2*2,:w//2*2]; return cv2.resize(q,(w//2,h//2),interpolation=cv2.INTER_AREA)
def trim(q,x,y): on=q[...,3]>8; ys,xs=np.where(on); a,b,c,d=ys.min(),ys.max()+1,xs.min(),xs.max()+1; return np.ascontiguousarray(q[a:b,c:d]),x+int(c),y+int(a)
_remap=cv2.remap
def spy(src,mx,my,how,**k):
    if how==cv2.INTER_CUBIC and src.ndim==3 and src.shape[2]==4: FLOW.append((mx,my))
    return _remap(src,mx,my,how,**k)
class CV:
    "cv2 as mid sees it, so that the last way of bending can be measured"
    def __getattr__(s,n): return spy if n=='remap' else getattr(cv2,n)
mid.cv2=CV()
BACK=(150,150,150)
def head(S,q,t,ox,oy):
    "a head that turns is not bent: that of the painting is put there as it is. Below the chin only where the body is"
    H,W=t.shape[:2]; al=S[...,3]>128; rows=np.nonzero(al.sum(1)>14)[0]
    if not len(rows): return q
    y0=rows.min(); m=al.astype(np.uint8); m[y0+86:]=0; n,l,st,_=cv2.connectedComponentsWithStats(m); k=l[y0+6][al[y0+6]]; k=np.bincount(k).argmax() if len(k) else 1; xs=np.nonzero((l==k).any(0))[0]; u0,u1=max(0,xs.min()-8),min(S.shape[1],xs.max()+9); v0,v1=max(0,y0-4),y0+76
    G=mid.over(S[v0:v1,u0:u1]).astype(np.float32); F=cv2.copyMakeBorder(mid.over(t).astype(np.float32),60,60,60,60,cv2.BORDER_CONSTANT,value=BACK); ex,ey=u0-ox+60,v0-oy+60; px,py=max(0,ex-26),max(0,ey-18); W_=F[py:ey+18+G.shape[0],px:ex+26+G.shape[1]]
    if W_.shape[0]<=G.shape[0] or W_.shape[1]<=G.shape[1]: return q
    _,v,_,p=cv2.minMaxLoc(cv2.matchTemplate(W_,G,cv2.TM_CCOEFF_NORMED)); sx,sy=px+p[0]-60-u0,py+p[1]-60-v0
    M=np.float32([[1,0,sx],[0,1,sy]]); N=cv2.warpAffine(S,M,(W,H),flags=cv2.INTER_NEAREST); c0,c1=u0+sx,u1+sx; Y,X=np.mgrid[0:H,0:W].astype(np.float32); hm=cv2.GaussianBlur(cv2.warpAffine(cv2.dilate((l==k).astype(np.uint8)*255,np.ones((5,5))),M,(W,H)),(0,0),1.5).astype(np.float32)/255
    f=np.where(Y<y0+sy+72,np.clip(np.minimum(X-c0+14,c1+14-X)/8,0,1),hm*np.clip((y0+sy+90-Y)/9,0,1)); body=cv2.GaussianBlur(cv2.dilate((q[...,3]>90).astype(np.uint8),np.ones((5,5),np.uint8)).astype(np.float32),(0,0),1.2); f=np.where(Y<y0+sy+58,f,f*body)
    c=mid.over(S[y0:y0+76,u0:u1]); cloth=np.zeros((H,W),np.float32); b,g,r=(N[...,z] for z in range(3)); blue=((b>r+8)&(b>g+6)&(b<112)&(b>26)&(N[...,3]>200)&(Y>y0+sy+56)).astype(np.uint8); f=f*(1-cv2.GaussianBlur(cv2.morphologyEx(blue,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),1.)); f=f[...,None]; return q*(1-f)+N*f
def one(S,T,x,y,ox,oy):
    "the painting S in the shape of what the network drew (half the size). x, y: where that lies in the frame of the first painting, ox, oy: where S lies there"
    t=T[...,[2,1,0,3]].astype(np.float32); H,W=t.shape[0]*2,t.shape[1]*2; t=np.clip(cv2.resize(t,(W,H),interpolation=cv2.INTER_CUBIC),0,255); FLOW.clear(); q=mid.bend(S,t,2*(x-ox),2*(y-oy)); e=mid.off(q,t); on=t[...,3]>128; ys=np.nonzero(on.sum(1)>14)[0]; hd=on.copy(); hd[ys.min()+100:]=0; mx,my=FLOW[-1]
    if (e[hd]>24).mean()>.16: q=head(S,q,t,2*(x-ox),2*(y-oy))
    n,l,st,_=cv2.connectedComponentsWithStats((q[...,3]>60).astype(np.uint8),connectivity=8); k=cv2.connectedComponentsWithStats((S[...,3]>60).astype(np.uint8),connectivity=8)[2][1:,4]; own=sorted(k)[-2] if len(k)>1 else 0
    for k in range(1,n):
        if st[k,4]<max(1500,st[1:,4].max()*.03) and st[k,4]>own*1.5: q[cv2.dilate((l==k).astype(np.uint8),np.ones((5,5),np.uint8))>0]=0
    al=np.clip((q[...,3]-127)*1.25+127,0,255); q=np.dstack([np.minimum(q[...,:3]*(al/np.maximum(q[...,3],1))[...,None],al[...,None]),al])
    J=np.gradient(mx,axis=1)*np.gradient(my,axis=0)-np.gradient(mx,axis=0)*np.gradient(my,axis=1); J=cv2.GaussianBlur(J.astype(np.float32),(0,0),2); o=q[...,3]>128; e=mid.off(q,t)
    return q,(float(((J<.42)|(J>2.4))[o].mean()),float((e>30)[o|on].mean()),float((o^on).sum()/max(1,on.sum())))
def make(i,j,f,dx,dy):
    "one quarter of the way out of the first, the middle out of the first and out of the second, three quarters out of the second"
    A,B=art(i),art(j); B=np.ascontiguousarray(B[:,::-1]) if f else B; a,b=small(A),small(B); sx,sy=round(dx/2),round(dy/2); h,w=a.shape[:2]; H,W=b.shape[:2]; x0,y0=min(0,sx)-RIM,min(0,sy)-RIM; cw,ch=max(w,sx+W)+RIM-x0,max(h,sy+H)+RIM-y0
    def place(q,x,y): o=np.zeros((ch,cw,4),np.float32); o[y-y0:y-y0+q.shape[0],x-x0:x-x0+q.shape[1]]=q; return o
    P,Q=place(a,0,0),place(b,sx,sy); g=ground(a,b); ca,cb=comp(P,g),comp(Q,g); m=film.mid(ca,cb); R=[]; bads=[]
    for q,n in ((film.mid(ca,m),1),(m,1),(m,2),(film.mid(m,cb),2)): q2,v=one(bgr(A) if n==1 else bgr(B),key(q,g),x0,y0,*((0,0) if n==1 else (sx,sy))); bads.append(v); R.append(trim(q2,2*x0,2*y0))
    return R,bads
def keep(o,dx,dy,R,bads): pickle.dump((dx,dy,[(zlib.compress(np.clip(np.round(q),0,255).astype(np.uint8).tobytes(),4),q.shape,x,y) for q,x,y in R],bads),open(o,'wb'))
def sheet(i,j,f,dx,dy,R,bads,s=.36):
    A,B=art(i),art(j); B=B[:,::-1] if f else B; it=[(A,0,0)]+[(r[0][...,[2,1,0,3]],r[1],r[2]) for r in R]+[(B,dx,dy)]; x0=min(q[1] for q in it); y0=min(q[2] for q in it); w=max(q[1]+q[0].shape[1] for q in it)-x0; h=max(q[2]+q[0].shape[0] for q in it)-y0; row=[]
    for n,(q,x,y) in enumerate(it): o=np.zeros((h,w,4),np.float32); o[y-y0:y-y0+q.shape[0],x-x0:x-x0+q.shape[1]]=q; im=cv2.resize(bg(o)[...,::-1],None,fx=s,fy=s,interpolation=cv2.INTER_AREA).copy(); cv2.putText(im,f'{i}-{j}{"f" if f else ""}' if n==0 else ' '.join('%d'%(100*v) for v in bads[n-1][:3]) if n<5 else '',(2,11),0,.36,(255,255,255),1); row.append(im)
    return np.hstack(row)
if __name__=='__main__':
    P,N=(int(ARGS[1]),int(ARGS[2])) if len(ARGS)>2 else (0,1); os.makedirs('net',exist_ok=True)
    for n,l in enumerate(l for l in open(ARGS[0]) if l.strip()):
        i,j,f,dx,dy=map(int,l.split()[:5]); o=f'net/{i}_{j}_{f}.pkl'
        if n%N!=P or (os.path.exists(o) and len(pickle.load(open(o,'rb')))==4): continue
        t=time.time(); R,bads=make(i,j,f,dx,dy); keep(o,dx,dy,R,bads); cv2.imwrite(o[:-3]+'jpg',sheet(i,j,f,dx,dy,R,bads),[1,90]); print(i,j,f,' | '.join(' '.join('%.2f'%v for v in b) for b in bads),round(time.time()-t),'s',flush=True)
    print('ALL')
