"""Low in his flying chair does something with his hands: eleven/act_suits_tool48.mp4 -> out/act_lowsuit_slant48.0 (takes the wrench out and stretches his arm), .1 (pulls at it), out/act_lowsuit_behind48.2 (his claw tool, from behind), act_mix_com52.mp4 -> .slant52.2 (pushes himself off);
and the turn of suitturn.py once more, for the scenes: out/act_lowsuit_slant49.npz. Laid over the paintings of the game by their packs, which do not move at first"""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2,time
from key import *
from canon import pre,straight,warp,FX,FY,colours,distinct
from suits import nocross
from suitturn import painting,box_,gray,tones,W,H,R
R=np.float32((480,700)); W=900 # his arm reaches far to the left
def joints(D,box):
    J=np.zeros((len(D),34,2),np.float32); top=np.nonzero(D[0][...,3].max(1)>127)[0][0]
    for i in range(len(D)):
        J[i,33]=(0,(top+42+box[1])/FY)
        for z,(a,b) in {23:(8,-200),24:(-8,-200),25:(12,-130),26:(-12,-130),27:(14,-50),28:(-14,-50),29:(14,-8),30:(-14,-8),31:(14,-8),32:(-14,-8)}.items(): J[i,z]=(a,b)
    return J
def save(clip,D,t):
    al=D[...,3].max(0)>0; ys,xs=np.nonzero(al); x0,y0,x1,y1=max(0,xs.min()-8),max(0,ys.min()-8),min(D.shape[2],xs.max()+9),min(D.shape[1],ys.max()+9); D=D[:,y0:y1,x0:x1]; box=np.int32((x0-R[0],y0-R[1],x1-R[0],y1-R[1])); np.savez_compressed('out/act_%s.npz'%clip,D=D,J=joints(D,box),box=box,t=np.array(t,float),ground=np.float32((0,0))); print(clip,D.shape,box.tolist(),flush=True)
def place(q,T,part):
    "the painting T is as high and as wide as that, but only this part of it (columns of the painting) counts"
    A=box_(T[...,3]); m=T[...,3]>127; B=box_(q[...,3]); best=None
    for sy in (np.linspace(.92,1.08,9)*(A[3]-A[1])/(B[3]-B[1])):
        for wide in (1.,1.27):
            sx=sy*wide*FX/FY; M=np.float32([[sx,0,A[2]-B[2]*sx],[0,sy,A[1]-B[1]*sy]]); f=warp(pre(q),M,(W,H)); mm=np.zeros((H,W),np.uint8); mm[:,part[0]:part[1]]=cv2.dilate((T[...,3]>10).astype(np.uint8),np.ones((11,11),np.uint8))[:,part[0]:part[1]]*255; mm[int(R[1]-FY*170):]=0
            try: cc,Q=cv2.findTransformECC(gray(T),gray(f),np.eye(2,3,dtype=np.float32),cv2.MOTION_AFFINE,(3,120,1e-5),mm,3)
            except cv2.error: continue
            I_=cv2.invertAffineTransform(Q); I_[0,1]=I_[1,0]=0; N=(np.vstack([I_,[0,0,1]])@np.vstack([M,[0,0,1]]))[:2].astype(np.float32)
            if best is None or cc>best[0]: best=(cc,N)
    return best
def own(film,k):
    "one of the three, in a strip of the picture that holds him all the time: what is loose and small belongs to the nearest one"
    F=frames('/home/claude/work/drawn/eleven/%s.mp4'%film); O=[]; X=[10**6,0]
    for f in F:
        c=np.round(cut(f)).astype(np.uint8); q,l,st,ce=cv2.connectedComponentsWithStats((c[...,3]>0).astype(np.uint8),connectivity=8); L=sorted([j for j in range(1,q) if st[j,4]>9000],key=lambda j:ce[j,0]); assert len(L)==3,len(L); m=l==L[k]
        for j in range(1,q):
            if 60<st[j,4]<=9000 and min(range(3),key=lambda z:max(st[L[z],0]-st[j,0]-st[j,2],st[j,0]-st[L[z],0]-st[L[z],2]))==k: m|=l==j
        xs=np.nonzero(m.any(0))[0]; x0,x1=max(0,xs[0]-4),min(m.shape[1],xs[-1]+5); O.append((x0,nocross(c*m[...,None])[:,x0:x1])); X=[min(X[0],x0),max(X[1],x1)]
    P=np.zeros((len(O),F.shape[1],X[1]-X[0],4),np.uint8)
    for i,(x,q) in enumerate(O): P[i,:,x-X[0]:x-X[0]+q.shape[1]]=q
    return P
CLIPS=(('act_suits_tool48',0,3,'lowsuit_slant48.0',(470,760)),('act_suits_tool48',1,3,'lowsuit_slant48.1',(470,760)),('act_suits_tool48',2,4,'lowsuit_behind48.2',(395,760)),
 ('act_mix_com52',2,3,'lowsuit_slant52.2',(470,760))) # film, which of the three, seen from where, clip, which columns of the painting count
def tool(only=()):
    shift=np.float32([[1,0,R[0]-380],[0,1,0]])
    for film,k,s,clip,part in CLIPS:
        if only and clip not in only: continue
        T=cv2.warpAffine(painting('low',s),shift,(W,H)); P=own(film,k); cc,M=place(P[0],T,part); K=tones(straight(T),straight(warp(pre(P[0]),M,(W,H)))); I=distinct(P); D=np.zeros((len(I),H,W,4),np.uint8)
        for z,i in enumerate(I): q=straight(warp(pre(P[i]),M,(W,H))); D[z]=np.dstack([(q[...,:3]@K[:,:3].T+K[:,3]).clip(0,255),np.where(q[...,3]<6,0,q[...,3])]).round().astype(np.uint8)
        print(clip,'fits %.3f'%cc,'size %.3f %.3f'%(M[0,0]/FX,M[1,1]/FY),'tones',np.round([K[0,0],K[1,1],K[2,2]],2),'different',len(I)); g=lambda q:(q[...,:3]*(q[...,3:]/255.)+np.float32((70,80,100))*(1-q[...,3:]/255.)).clip(0,255).astype(np.uint8)[...,::-1]; cv2.imwrite('/tmp/st_%s.jpg'%clip,np.hstack([g(straight(T)),g(D[0]),g(D[len(D)//3]),g(D[2*len(D)//3])])[60:760]); save(clip,D,I)
def turn():
    z=np.load('out/lowsuit_turn.npz'); D=z['fb_D']; np.savez_compressed('out/act_lowsuit_slant49.npz',D=D,J=z['fb_J'],box=z['box'],t=np.arange(len(D))*2.,ground=np.float32((0,0))); print('turn',D.shape)
if __name__=="__main__":
    if len(sys.argv)<2: turn()
    tool(sys.argv[1:])
