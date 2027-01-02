"""python3 eyes.py : the sharp eyes of the pictures everybody was made from, open, half shut and shut, for the faces of the game -> eyes.pkl, and a sheet"""
from cut import field,spread
from base import *
from locate import crops
from scipy import ndimage as nd
import json,pickle,table
K=6; R=2
# brow and eye of each side: x0,y0,x1,y1 in the face, and how soft its edge is on the left
BOX={('low','front'):[(38,45.5,62,60.5),(66,45.5,91,60.5)],('low','slant'):[(55,43.5,83.5,59.5),(42.6,45,52,58,1)],('low','side'):[(52,43.5,79.5,60)],
 ('brink','front'):[(40,52.5,62.5,65.5),(65.5,52.5,89,65.5)],('brink','slant'):[(54,42.5,79,58)],('brink','side'):[(52,41.5,77.5,57)],
 ('maggie','front'):[(42.5,48.5,59.5,63.5),(66.5,48.5,87,63.5)],('maggie','slant'):[(60,50,84,64.5),(46.5,53,54.5,64,1)],('maggie','side'):[(52,46,77,62)],
 ('lowsuit','front'):[(38,45.5,63.5,61.5),(65.5,45.5,91,61.5)],('lowsuit','slant'):[(56,45,84.5,61),(42.2,46,53.5,60,1)],('lowsuit','side'):[(51.5,47.5,72.5,62.5)],
 ('brinksuit','front'):[(37.5,50.5,64,63.5),(65.5,50.5,93,63.5)],('brinksuit','slant'):[(53.5,43.5,84.5,58),(41.3,45,50.3,57,1)],('brinksuit','side'):[(50.5,39.5,75,55.5)],
 ('maggiesuit','front'):[(40.5,49.5,62,64.5),(65,49.5,87.5,64.5)],('maggiesuit','slant'):[(59,48,83.5,63.5),(46.8,50.5,55,63.5,1)],('maggiesuit','side'):[(50.5,48.5,75,64)]}
W6=json.load(open('where.json'))
def big(img,M): S=np.array([[K,0,(K-1)/2],[0,K,(K-1)/2],[0,0,1.]]); return cv2.warpAffine(img,(S@np.vstack([M,[0,0,1]]))[:2].astype(np.float32),(FW*K,FH*K),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
# every eye: left corner, right corner, where its upper lid is highest and its lower one lowest, read off eyes1.py
EYE={('low','front'):[(42.4,55.5,56.6,55.5,53.2,57.3),(72,55.5,85.2,55,53.2,57.4)],('low','slant'):[(64.2,52.6,77.4,52.2,51.1,55.2),(43.4,53.3,50.9,53,51.9,55.8)],('low','side'):[(61.9,53,73,53.1,51.7,56)],
 ('brink','front'):[(45.7,60.8,58.6,60.4,58.5,62.4),(72.1,60.4,83.2,60,58.3,62.4)],('brink','slant'):[(63.4,51.6,72.9,51.6,49.5,53.4)],('brink','side'):[(60.1,51.5,68.4,50.5,49.4,52.9)],
 ('maggie','front'):[(41.2,57.7,55.5,59.5,55.8,61.5),(70.5,59.6,84.1,57.4,55.8,61.6)],('maggie','slant'):[(65.9,60.1,79.8,59.9,57.9,62.8),(48,58.9,54.4,61,58.2,63.3)],('maggie','side'):[(58.4,56.1,72.7,56.8,54.5,60.5)],
 ('lowsuit','front'):[(43.8,56,56.6,56,53.6,57.9),(72,55.6,84.7,55.5,53.5,57.6)],('lowsuit','slant'):[(66.3,55.1,78.8,54.9,52.8,57.1),(45.4,54,52.9,54,52.8,57.2)],('lowsuit','side'):[(58.1,56.7,66,57.1,55.1,58.9)],
 ('brinksuit','front'):[(41.3,58.4,54.9,59.2,56.4,61.1),(72.9,59.4,86.2,58.4,56.4,60.9)],('brinksuit','slant'):[(63.9,52.8,76.4,51.5,49.6,54.1),(45,52,50,51.4,50.6,54.4)],('brinksuit','side'):[(58.6,48.3,67,48.5,47.1,51.4)],
 ('maggiesuit','front'):[(40.9,57.9,55.2,60.2,55.7,61.3),(70.9,59.9,84.5,57.7,55.7,61.6)],('maggiesuit','slant'):[(66.6,60.4,79.4,59.3,56.8,62.5),(48.8,57.4,55.2,60.4,56.3,62.2)],('maggiesuit','side'):[(57.4,56.3,73.1,60,56.6,61.6)]}
def lids(c,e,t,Sg):
    "the same with the upper lid down: t 0..1"
    xl,yl,xr,yr,yt,yb=e; H,W=c.shape[:2]; yy,xx=np.mgrid[0:H,0:W].astype(np.float32); fx=(xx+.5)/K-.5; fy=(yy+.5)/K-.5; u=(fx-xl)/(xr-xl); v=np.clip(u,0,1); bump=(4*v*(1-v))**.75; base=yl+(yr-yl)*v; mid=(yl+yr)/2
    top=base+(yt-.45-mid)*bump; low=base+(yb+.35-mid)*bump; at=base+.25*t+((yt+.5)*(1-t)+(yb-.45)*t-mid)*bump
    ends=np.clip((u*(xr-xl)+.9)/.9,0,1)*np.clip(((1-u)*(xr-xl)+.9)/.9,0,1); r=c.astype(np.float32).copy(); tone=Sg*np.float32((.95,.92,.92)); deep=Sg*np.float32((.84,.78,.78))
    k=np.clip((fy-top)/.35+.5,0,1)*np.clip(((low if t>.8 else at)-fy)/.35+.5,0,1)*ends; r=r*(1-k[...,None])+tone*k[...,None]
    d=np.clip(1-np.abs(fy-top-.75)/.55,0,1)*np.clip(bump*1.5-.2,0,1)*.55; r=r*(1-d[...,None])+deep*d[...,None] # the fold above the lid
    thick=.34+.42*bump; i=np.clip((thick-np.abs(fy-at))/.25+.5,0,1)*np.clip((u*(xr-xl)+.6)/.5,0,1)*np.clip(((1-u)*(xr-xl)+.6)/.5,0,1); i=cv2.GaussianBlur(i.astype(np.float32),(0,0),.8); return r*(1-i[...,None])+np.float32((40,22,20))*i[...,None]
if __name__=='__main__':
    C=crops(); T=Takes(); O={}; SH=[]
    for p,n in enumerate(PEOPLE):
        for s in range(3):
            v=SIGHT[s]; t=T.find(p,0,s)[0]; stand=face_of(T,t,0); c=big(C[n,s],np.array(W6[n+' '+v])).astype(np.float32); B=BOX[n,v]
            A=[]
            for b in B:
                x0,y0,x1,y1=b[:4]; m=(x0+x1)/2; A+=[(m,y0-2.5),(x0+3,y1+2.5),(x1-3,y1+2.5)] if len(B)==2 else [(x0+4,y0-2),(m,y0-2.5),(x1-4,y0-2),(x0+4,y1+2.5),(m,y1+2.5),(x1-4,y1+2.5)]
            A=np.array(A); Tg,og=field((stand,1,0,0),A); Ts,os_=field((c,K,0,0),A); ok=og&os_; 
            if not ok.any(): ok=og|True
            yy,xx=np.mgrid[0:FH*K,0:FW*K].astype(np.float32); fx=(xx+.5)/K-.5; fy=(yy+.5)/K-.5; Sg=spread(Ts,ok,A,fx,fy); Sl=spread(Tg,ok,A,fx,fy); G=Sl/np.maximum(Sg,1)
            if (n,v)==('brink','slant'): # two red strokes that do not belong there
                k=np.clip(1.4-np.hypot((fx-60)/3.6,(fy-52.6)/1.5),0,1)[...,None]; k=np.clip(k*3,0,1); c=c*(1-k)+Sg*k
            st=[c,c,c]
            for e in EYE[n,v]: st=[st[0],lids(st[1],e,.5,Sg),lids(st[2],e,1.,Sg)]
            M=np.zeros((FH*K,FW*K),np.float32)
            for b in B:
                x0,y0,x1,y1=b[:4]; l=b[4] if len(b)>4 else 3.; w=np.clip((fx-x0)/l,0,1)*np.clip((x1-fx)/3,0,1)*np.clip((fy-y0)/2.4,0,1)*np.clip((y1-fy)/2.4,0,1); M=np.maximum(M,w)
            X0=int(min(b[0] for b in B)-2); X1=int(max(b[2] for b in B)+3); Y0=int(min(b[1] for b in B)-2); Y1=int(max(b[3] for b in B)+3); w,h=(X1-X0)*R,(Y1-Y0)*R; X,Y=np.meshgrid(X0+(np.arange(w)+.5)/R-.5,Y0+(np.arange(h)+.5)/R-.5); P=[]
            for q in st:
                sat=(q.max(2)-q.min(2))/np.maximum(q.max(2),1); k=np.clip((sat-.18)/.25,0,1)[...,None]; z=(q*(G*k+G.mean(2,keepdims=True)*(1-k))).clip(0,255); F=np.dstack([z,np.zeros_like(M),M*255]).astype(np.float32); F=cv2.GaussianBlur(F,(0,0),.42*K/R); F=cv2.remap(F,((X+.5)*K-.5).astype(np.float32),((Y+.5)*K-.5).astype(np.float32),cv2.INTER_LINEAR); P.append(F.clip(0,255).round().astype(np.uint8))
            O[n,v]=dict(x=X0,y=Y0,px=P,skin=A,tone=np.where(ok[:,None],Tg,0)); print(n,v,'places of use',int(ok.sum()),(X0,Y0,w,h))
            # to look at
            f=cv2.resize(stand,None,fx=5,fy=5,interpolation=cv2.INTER_CUBIC); r=[on(f,(84,92,104))]
            for q in P:
                u=cv2.warpAffine(q.astype(np.float32),np.float32([[2.5,0,X0*5+.75],[0,2.5,Y0*5+.75]]),(FW*5,FH*5),flags=cv2.INTER_LINEAR); a=u[...,4:]/255; z=f.copy(); z[...,:3]=z[...,:3]*(1-a)+u[...,:3]*a; z[...,3:]=z[...,3:]*(1-a)+255*a; r.append(on(z.clip(0,255),(84,92,104)))
            SH.append(np.hstack([q[34*5:72*5,34*5:100*5] for q in r]))
    pickle.dump(O,open('eyes.pkl','wb')); I=np.hstack([np.vstack(SH[:9]),np.vstack(SH[9:])]); cv2.imwrite('/dev/shm/m/e2.png',I[...,::-1]); print(I.shape)
