"python3 patch.py : cells.pkl -> mouths.npz, and a sheet with all of them on the faces of the game"
from cut import *
from blank import PLAIN,spline
def extent(img,k,ox,oy,L,dy,s):
    "from where to where a shut mouth goes: where the line is darker than the skin beside it"
    l=cv2.GaussianBlur(img[...,:3].astype(np.float32)@np.float32((.3,.55,.15)),(0,0),.4*k); xs=np.arange(L[0,0]-7,L[3,0]+9,.25); v=[]
    for x in xs:
        yc=np.interp(x,L[:,0],L[:,1])+dy; ys=np.arange(yc-1.6,yc+1.61,.2); z=cv2.remap(l,np.float32([[(x-ox)*k]]*len(ys)),np.float32([[(y-oy)*k] for y in ys]),cv2.INTER_LINEAR)[:,0]; far=np.arange(yc-4,yc-2.4,.2); b=cv2.remap(l,np.float32([[(x-ox)*k]]*len(far)),np.float32([[(y-oy)*k] for y in far]),cv2.INTER_LINEAR)[:,0]; v.append(np.median(b)-z.min())
    v=np.array(v); m=(xs>L[1,0])&(xs<L[2,0]); t=.38*np.median(v[m]); i=int(len(xs)//2); a=b=i
    while a>0 and v[a-1:a+1].max()>t: a-=1
    while b<len(xs)-1 and v[b:b+2].max()>t: b+=1
    return xs[a],xs[b]
if __name__=='__main__':
    O=pickle.load(open('/dev/shm/m/cells.pkl','rb')); T=Takes(); P={}; SH=[]
    for p,n in enumerate(PEOPLE):
        for s,v in enumerate(SIGHT[:3]):
            q=table.FACES[n,v]; L=np.array(q['line'],float)-.5; A=np.array(q['skin'],float)-.5; t=T.find(p,0,s)[0]; stand=face_of(T,t,0); C=O[n,v]['cells']; dy=-O[n,v]['dy'] # the drawn one lies so much lower
            a=extent(stand,1,0,0,L,0,s); b=extent(C[0],K,RX,RY,L,dy,s); dx=((b[0]+b[1])-(a[0]+a[1]))/2 if s==0 else 0.; 
            Tg,og=field((stand,1,0,0),A); P[n,v,'tone']=(Tg,og); wi,ab,be=WIDE[v]; x0=int(np.floor((L[0,0]-(7 if s==2 else wi)-1))); x1=int(np.ceil(L[3,0]+wi+1)); y0=int(np.floor(L[:,1].min()-ab-1)); y1=int(np.ceil(L[:,1].max()+be+1)); w,h=(x1-x0)*R,(y1-y0)*R
            X=x0+(np.arange(w)+.5)/R-.5; Y=y0+(np.arange(h)+.5)/R-.5; X,Y=np.meshgrid(X,Y); print(n,v,'his own from %.1f to %.1f, drawn from %.1f to %.1f'%(a+b),'dx %.2f dy %.2f'%(dx,dy),'box',x0,y0,w,h)
            for i,c in enumerate(C):
                c=c.astype(np.float32); cov=np.zeros((H,W),np.float32); yy,xx=np.mgrid[0:H,0:W]; fx=RX+xx/K-dx; fy=RY+yy/K-dy # where it goes to in the face
                Ts,os_=field((c,K,RX+0,RY+0),A+(dx,dy)); Sg=spread(Ts,os_,A,fx,fy); Sl=spread(Tg,og,A,fx,fy); G=Sl/np.maximum(Sg,1); sat=(c.max(2)-c.min(2))/np.maximum(c.max(2),1); k=np.clip((sat-.18)/.25,0,1)[...,None]
                if s==2: # what is beside the face
                    E=spline(np.array(PLAIN[n])-.5); at=np.interp(fy,E[:,1],E[:,0]); green=np.clip((c[...,1]-np.maximum(c[...,0],c[...,2])-6)/95,0,1); cov=green*(fx<at+6)
                    f=(c-cov[...,None]*np.float32((2,176,64)))/np.maximum(1-cov[...,None],.08); c=np.where(cov[...,None]>.02,f,c).clip(0,255)
                    if n.startswith('maggie'): # her hair is behind it
                        own=((c[...,0]-c[...,2]>22)&(c[...,0]>60))|(c.min(2)>120); own=nd.binary_opening(own&(cov<.5),np.ones((3,3))); first=np.where(own.any(1),own.argmax(1),W); first=nd.minimum_filter1d(first,5); first=nd.gaussian_filter1d(first.astype(float),1.2); cov=np.maximum(cov,np.clip((first[:,None]-1.3*K-xx)/2+.5,0,1)*(fx<at+8))
                col=c*(G*k+G.mean(2,keepdims=True)*(1-k)); col=col.clip(0,255)
                # the part of the face that it takes the place of
                e=np.clip((fx-L[0,0])/(L[3,0]-L[0,0]),0,1); line=np.interp(e,np.linspace(0,1,4),L[:,1]); 
                if s==2: W_=np.clip(np.minimum(fy-(line-ab),line+be-fy)/2.6,0,1)*np.clip((L[3,0]+wi-fx)/2.6,0,1)*np.clip((fx-(L[0,0]-7))/1.5,0,1)
                else:
                    l_,r_=L[0,0]-wi,L[3,0]+wi; m=(l_+r_)/2; out=np.abs(fx-m)/((r_-l_)/2); rr=np.sqrt(np.clip(1-out**4,0,1)); W_=np.clip(np.minimum(fy-(line-ab*rr),line+be*rr-fy)/2.6,0,1)*(out<1)*np.clip((1-out)*(r_-l_)/2/2.2,0,1)
                    if s==1: E=np.array(q['edge'],float)-.5; W_=W_*np.clip((fx-np.interp(fy,E[:,1],E[:,0]))/1.2,0,1)
                F=np.dstack([col*(1-cov[...,None]),cov*255,W_*255]).astype(np.float32); F=cv2.GaussianBlur(F,(0,0),.42*K/R); mx=((X+dx-RX)*K).astype(np.float32); my=((Y+dy-RY)*K).astype(np.float32); F=cv2.remap(F,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); F[...,:3]=F[...,:3]/np.maximum(1-F[...,3:4]/255,.05)
                P[n,v,i]=(x0,y0,F.clip(0,255).round().astype(np.uint8))
    pickle.dump(P,open('mouths.pkl','wb'))
