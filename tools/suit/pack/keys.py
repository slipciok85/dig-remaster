# the five views of the new sheet made right: no red cross, the middle box and its lamp as high in each of them as half from behind. suitpack/key_<v>.npy (premultiplied, size of the sheet)
from fitsheet import *
F=pickle.load(open(W_+'fit.pkl','rb')); SHOW='/dev/shm/t/keys.png'
def un(M,x,y): return (x-M[0,2])/M[0,0],(y-M[1,2])/M[1,1]
def cross(q):
    "the red cross on the sleeve: filled from around it"
    a=q[...,3]; k=np.maximum(a[...,None]/255,1e-3); c=(q[...,:3]/k).clip(0,255); r,g,b=[c[...,i] for i in range(3)]; m=((r>120)&(g<110)&(b<110)&(r>1.6*g)&(a>200)).astype(np.uint8); h=m.shape[0]; n,l,st,ce=cv2.connectedComponentsWithStats(m,connectivity=8); o=c.copy(); done=[]
    for j in range(1,n):
        x,y,w,hh,s_=st[j]
        if 250<s_<900 and 18<w<40 and 20<hh<44 and .2*h<y<.36*h and s_/(w*hh)<.72:
            X0,Y0,X1,Y1=x-22,y-22,x+w+22,y+hh+22; p=c[Y0:Y1,X0:X1]; al=a[Y0:Y1,X0:X1]; warm=(p[...,0]-np.maximum(p[...,1],p[...,2]))>14; near=cv2.dilate((l[Y0:Y1,X0:X1]==j).astype(np.uint8),np.ones((9,9),np.uint8))>0; z=(l[Y0:Y1,X0:X1]==j)|(near&warm); z=cv2.dilate(z.astype(np.uint8),np.ones((3,3),np.uint8))>0; L=p@np.float32((.3,.5,.2)); z&=~((L<95)&~warm); ok=(~z)&(L>150)&(al>250); ok=cv2.erode(ok.astype(np.uint8),np.ones((3,3),np.uint8))>0
            f=np.zeros_like(p); W=np.zeros(p.shape[:2],np.float32)
            for s2 in (2.5,5,10):
                w2=cv2.GaussianBlur(ok.astype(np.float32),(0,0),s2); c2=cv2.GaussianBlur(p*ok[...,None],(0,0),s2)/np.maximum(w2,1e-6)[...,None]; u=np.clip(w2/.12,0,1)*(1-W); f+=c2*u[...,None]; W+=u
            f/=np.maximum(W,1e-6)[...,None]; e=cv2.GaussianBlur(z.astype(np.float32),(0,0),.8)[...,None]; e=np.maximum(e,z[...,None]); D_=cv2.distanceTransform((al>150).astype(np.uint8),cv2.DIST_L2,5); k_=np.clip((3.6-D_)/1.0,0,1)[...,None]*z[...,None]; o[Y0:Y1,X0:X1]=(f*e+p*(1-e))*(1-k_)+np.float32((24,24,30))*k_; done.append((x,y,w,hh,int(s_)))
    return np.dstack([o*k.clip(0,1),a]).astype(np.float32),done
def rows(q,x0,x1,Y):
    "in the columns x0..x1 the rows are taken from elsewhere: Y = pairs (row here, row there), straight between them"
    a=np.array(Y,np.float32); y=np.arange(int(np.ceil(a[0,0])),int(a[-1,0])+1,dtype=np.float32); there=np.interp(y,a[:,0],a[:,1]); mx=np.tile(np.arange(x0,x1,dtype=np.float32),(len(y),1)); my=np.tile(there[:,None].astype(np.float32),(1,x1-x0)); o=q.copy(); o[int(y[0]):int(y[-1])+1,x0:x1]=cv2.remap(q,mx,my,cv2.INTER_CUBIC).clip(0,255); return o
def lower(q,L,M):
    "from the side: the lamp and the middle box stand a little lower, behind the helmet"
    h,w=q.shape[:2]; x=(np.arange(w)*M[0,0]+M[0,2])[None]; y=(np.arange(h)*M[1,1]+M[1,2])[:,None]; edge=np.interp(y[:,0],[70,92,95,103,114,126,138,150],EDGE)[:,None] # the outline of the helmet
    k=np.clip((x-edge)/1.2,0,1)*(y>70)*(y<149.5)*(x<406); return (L*k[...,None]+q*(1-k[...,None])).astype(np.float32)
EDGE=[334,335,337.5,346.5,353.3,356.8,358.3,357.4]
if __name__=='__main__':
    K=[]
    for v in range(5):
        q,d=cross(np.load(W_+'new_%d.npy'%v)); print(v,'crosses',d); M=F[3,v]; X=lambda x:int(round(un(M,x,0)[0])); Y=lambda y:un(M,0,y)[1]
        if v==4: L=rows(q,X(261.5),X(338.5),[(Y(66),Y(84)),(Y(112),Y(130)),(Y(139),Y(139)),(Y(141),Y(141))]); y9=int(Y(95)); o=q.copy(); o[y9:,X(261.5):X(338.5)]=L[y9:,X(261.5):X(338.5)]; o[:y9,X(282):X(319)]=L[:y9,X(282):X(319)]; q=o
        if v==2: L=rows(q,X(352),X(406),[(Y(62),Y(55)),(Y(149.5),Y(142.5))]); q=lower(q,L,M)
        K.append(q); np.save(W_+'key_%d.npy'%v,q)
    B=np.float32([96,98,110]); H=max(k.shape[0] for k in K); show=np.hstack([(k[...,:3]+B*(1-k[...,3:]/255)).clip(0,255)[80:520] for k in K]).astype(np.uint8)[...,::-1]; cv2.imwrite(SHOW,show); print(show.shape)

    M=F[3,2]; q=np.load(W_+'new_2.npy'); x0,y0=[int(k) for k in un(M,335,70)]; x1,y1=[int(k) for k in un(M,410,165)]; a=K[2]; z=lambda k:cv2.resize((k[y0:y1,x0:x1,:3]+B*(1-k[y0:y1,x0:x1,3:]/255)).clip(0,255).astype(np.uint8)[...,::-1],None,fx=7,fy=7,interpolation=cv2.INTER_NEAREST); cv2.imwrite('/dev/shm/t/v2z.png',np.hstack([z(q),z(a)]))
