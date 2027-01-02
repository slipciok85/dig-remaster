"""python3 cut.py : the mouths out of the six sheets -> mouths.pkl
Each of them is kept as what it does to the skin around it (colour divided by the colour of the skin), so that it takes the skin and the light of the drawing on which it is laid;
of a profile also what of it is outside of the face. In the face of the standing person, R pixels for one of it."""
from base import *
import json,pickle,table
from scipy import ndimage as nd
K=4.4; RX,RY=21.5,30.5; R=2; W,H=384,426
WIDE={'front':(10,8.5,11.5),'slant':(5,7.5,11.5),'side':(6.5,7.5,11.5)} # beside the corners, above the line, below it
g=lambda c:cv2.GaussianBlur(c[...,:3].astype(np.float32)@np.float32((.3,.55,.15)),(0,0),1.6)
def cell(I,s,i): return I[s*435:s*435+H,i*392:i*392+W]
def register(a,b,mask):
    "where cell b lies on cell a: a(x) = b(M x)"
    M=np.eye(2,3,dtype=np.float32); cc,M=cv2.findTransformECC(g(a),g(b),M,cv2.MOTION_AFFINE,(3,200,1e-6),mask,5); return cc,M
def field(f,A):
    "the colour of the skin everywhere, from the places A where nothing but skin is seen; f: a face in units of the face, k of its pixels for one"
    img,k,ox,oy=f; T=[]
    for x,y in A:
        u,v=int(round((x-ox)*k)),int(round((y-oy)*k)); n=max(1,int(1.2*k)); T.append(np.median(img[v-n:v+n+1,u-n:u+n+1,:3].reshape(-1,3),0))
    T=np.array(T,float); l=T@(.3,.55,.15); ok=np.abs(l-np.median(l))<16; return T,ok
def spread(T,ok,A,X,Y):
    w=np.stack([o/((X-x)**2+(Y-y)**2+12) for (x,y),o in zip(A,ok)]); return np.einsum('kyx,kc->yxc',w,T)/w.sum(0)[...,None]
def make():
    T=Takes(); OUT={}
    for p,n in enumerate(PEOPLE):
        I=cv2.imread('sheets/drawn_%s.png'%n)[...,::-1]; E=cv2.imread('/dev/shm/m/out/empty_%s.png'%n)[...,::-1]
        for s,v in enumerate(SIGHT[:3]):
            q=table.FACES[n,v]; L=np.array(q['line'],float)-.5; A=np.array(q['skin'],float)-.5; t=T.find(p,0,s)[0]; stand=face_of(T,t,0); empty=cell(E,s,0); C=[cell(I,s,i) for i in range(5)]
            mask=np.full((H,W),255,np.uint8); x0,x1,y0,y1=[int(z*K) for z in (L[0,0]-9-RX,L[3,0]+8-RX,L[:,1].min()-7-RY,L[:,1].max()+13-RY)]; mask[y0:y1,max(0,x0):x1]=0; mask[int(90*K-RY*K+60):]=0
            reg=[register(empty,c,mask) for c in C]
            C=[cv2.warpAffine(c,M,(W,H),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE) for c,(cc,M) in zip(C,reg)]
            # his own shut mouth and the drawn one: where is the line of each?
            def ridge(img,k,ox,oy,span):
                l=img[...,:3].astype(np.float32)@np.float32((.3,.55,.15)); P=[]
                for x in np.linspace(L[0,0]+(1.5 if s else 2.5),L[3,0]-3,24):
                    yc=np.interp(x,L[:,0],L[:,1]); ys=np.arange(yc-span,yc+span,.1); z=cv2.remap(l,np.float32([[(x-ox)*k]]*len(ys)),np.float32([[(y-oy)*k] for y in ys]),cv2.INTER_LINEAR)[:,0]; d=np.clip(np.percentile(z,80)-z,0,None); d[d<d.max()*.55]=0; P.append((x,(ys*d).sum()/max(d.sum(),1e-6),d.max()))
                return np.array(P)
            a=ridge(stand,1,0,0,2.2); b=ridge(C[0],K,RX,RY,4.); dy=float(np.median(a[:,1]-b[:,1]))
            # how wide it is: the darkest row along the line
            OUT[n,v]=dict(cells=C,reg=[(round(float(cc),3),np.round(M,3).tolist()) for cc,M in reg],dy=dy); print(n,v,'laid on',[round(float(cc),3) for cc,_ in reg],'moved by',[tuple(np.round(M[:,2]/K,1)) for _,M in reg][:2],'line apart %.2f'%dy,flush=True)
    return OUT
if __name__=='__main__':
    O=make(); pickle.dump(O,open('/dev/shm/m/cells.pkl','wb'))
