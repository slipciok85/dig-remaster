# from the side, half from behind and from behind: the pack is in front. rest_<p>_<v>.npz
from idle60 import *
from squash import squash
REG={2:(356,100),3:(290,100),4:(195,118)}
def motion(p,v):
    q=TR[p,v]; x0,y0=REG[v]; L=[]
    for cc,dx,dy,a in q:
        c,s_=np.cos(np.radians(a)),np.sin(np.radians(a)); R=np.array([[c,-s_],[s_,c]]); t=np.array([x0+dx,y0+dy])-R@np.array([x0,y0]); L.append(np.c_[R,t])
    return smoothed(np.array(L),1.5)
warp=lambda q,M:cv2.warpAffine(q,M,(W,H),flags=cv2.INTER_CUBIC if q.ndim==3 else cv2.INTER_LINEAR)
P3=[(350.4,106.3),(350.0,100),(354,83.5),(360.4,79),(372,79),(378.9,83.5),(382.8,98.9),(383.8,105.4),(401,105.6),(412.2,117),(413.2,137.8),(443.5,137.4),(455.6,150.4),(455.6,262.3),(463,262.3),(470,272.5),(470,334.5),(463,344),(455.6,345),(455.6,367.8),(430.4,393.3),(398,398.5),(325.5,400.4),(280.5,400.6),(280.9,356.3),(284.6,319),(284.4,199),(285.6,150.4),(295.7,138.2),(319.4,136),(319.4,118.3),(330,106.5)]
EDGE_=([70,92,95,103,114,126,138,150],[334,335,337.5,346.5,353.3,356.8,358.3,357.4])
def film(p,v):
    t=s.find(p,0,v)[0]; C,A=s.draw(t); O=[prem(q[...,:3],q[...,3]) for q in (place(C[i],A[i],t) for i in range(len(C)))]; n=key(p,v); n=toned(n,tone(p,v,n,O[0])); M=motion(p,v); X,Y=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32)); ones=np.ones((H,W),np.float32)
    if v==3:
        spr=n*poly(P3,.5)[...,None]; off=((X>347)&(Y<146)|(X>413)&(Y<396)).astype(np.float32); hole=None
    elif v==4:
        n=squash(n)
        # everything above his shoulders is new: helmet, box, lamp; below it the pack
        pk=[(184,149),(196,133),(200,131),(412,131),(412,372),(404.5,400.6),(192.5,400.6),(184,372)]; hl=[(172,284),(177,268),(188,263),(203,268),(203,346),(190,350),(176,345),(173,335)]; hr=[(x*-1+596.5,y) for x,y in hl]; top=(Y<150)&(X>215)&(X<388)|(Y<186)&(X>183)&(X<413)
        m=np.maximum.reduce([poly(pk,.5),poly(hl,.5),poly(hr,.5),top.astype(np.float32)]); spr=n*m[...,None]; off=(Y<187).astype(np.float32)*((X>188)&(X<430)|(Y<150)).astype(np.float32)
    else:
        e=np.interp(Y[:,0],*EDGE_)[:,None]; left=np.where(Y<152,e-4.5,np.where(Y<345,346,357.5)); left=np.where((Y>=146)&(Y<160),e-4.5+(346-e+4.5)*np.clip((Y-150)/10,0,1),left); m=np.clip((X-left)/1.2+.5,0,1)*(Y>60)*(Y<400); spr=n*m[...,None]; off=m
    return O,spr,off,M
def make(p,v,pick=None):
    O,spr,off,M=film(p,v); R=[]
    for i in (range(len(O)) if pick is None else pick): R.append(over(O[i]*(1-warp(off,M[i]).clip(0,1))[...,None],warp(spr,M[i]).clip(0,255)))
    return R
if __name__=='__main__':
    R=[]
    for p,v in ((3,2),(3,3),(3,4),(4,2),(4,3),(4,4)):
        q=make(p,v,(0,40,70,110,135,160)); R.append(np.hstack([(o[...,:3]+BG*(1-o[...,3:]/255)).clip(0,255).astype(np.uint8)[40:460,120:490,::-1] for o in q]))
    cv2.imwrite('/dev/shm/t/bk1.jpg',cv2.resize(np.vstack(R[:3]),None,fx=.85,fy=.85,interpolation=cv2.INTER_AREA),[1,92]); cv2.imwrite('/dev/shm/t/bk2.jpg',cv2.resize(np.vstack(R[3:]),None,fx=.85,fy=.85,interpolation=cv2.INTER_AREA),[1,92])
