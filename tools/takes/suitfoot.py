"""the three in their suits on their own feet, room 15: eleven/act_suits_foot<1|2>.mp4 -> out/act_<low|brink|mag>suit_foot<1|2>.npz, laid over the paintings of the game like all the others
python3 suitfoot.py cut;  python3 suitfoot.py make -> av1/act.<who>suit_foot<n>.ivf .npz and match/foot.pkl"""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2,time,pickle
from key import *
from canon import pre,straight,warp,FX,FY,distinct,colours
from suits import nocross
from acts import load,art
D_='/home/claude/work/drawn/'
WHO=[('low',725,0),('brink',716,1),('mag',721,0)]; TAKE={1:(0,),2:(0,1,2)}
def one(film):
    F=frames(D_+'eleven/act_suits_foot%d.mp4'%film); C=np.stack([np.round(cut(f)).astype(np.uint8) for f in F]); n,h,w=C.shape[:3]; A,P=load()
    q0,l0,st0,ce0=cv2.connectedComponentsWithStats((C[0,...,3]>60).astype(np.uint8),connectivity=8); big=sorted([k for k in range(1,q0) if st0[k,4]>4000],key=lambda k:ce0[k,0]); assert len(big)==3,len(big); cx=[ce0[k,0] for k in big]; edge=[0,(cx[0]+cx[1])/2,(cx[1]+cx[2])/2,w]
    for k in TAKE[film]:
        p,a,turn=WHO[k]; own=[]
        for i in range(n):
            q,l,st,ce=cv2.connectedComponentsWithStats((C[i,...,3]>0).astype(np.uint8),connectivity=8); m=np.zeros((h,w),bool)
            for j in range(1,q):
                if edge[k]<=ce[j,0]<edge[k+1]: m|=l==j
            x0,x1=max(0,int(edge[k])-60),min(w,int(edge[k+1])+60); own.append((C[i]*m[...,None])[:,x0:x1])
        I=distinct(np.stack(own)); D=np.stack([nocross(own[i]) for i in I]); T=art(A,a).astype(np.float32); T=T[:,::-1].copy() if turn else T; T=np.dstack([np.where(T[...,3:]>0,T[...,:3]/np.maximum(T[...,3:]/255,1e-3),0).clip(0,255),T[...,3]])
        ys,xs=np.nonzero(T[...,3]>127); a0=(xs.min(),ys.min(),xs.max()+1,ys.max()+1); sole=ys.max()+1; feet=np.nonzero((T[int(sole-60):sole,:,3]>127).any(0))[0]; mid_=(feet.min()+feet.max())/2; ys,xs=np.nonzero(D[0][...,3]>127); b0=(xs.min(),ys.min(),xs.max()+1,ys.max()+1); sy=(a0[3]-a0[1])/(b0[3]-b0[1]); W,H=900,860; R=np.float32((450,740)); MT=np.float32([[FX,0,R[0]-mid_*FX],[0,FY,R[1]-(sole-6)*FY]]); TT=warp(pre(T),MT,(W,H)); M=np.float32([[sy*FX,0,R[0]+(a0[0]-b0[0]*sy-mid_)*FX],[0,sy*FY,R[1]+(a0[1]-b0[1]*sy-(sole-6))*FY]]); g=lambda q:cv2.GaussianBlur((q[...,:3]@np.float32((.3,.5,.2))+(255-q[...,3])*.45)/255,(0,0),2.5).astype(np.float32); one_=warp(pre(D[0]),M,(W,H)); mm=cv2.dilate((TT[...,3]>10).astype(np.uint8),np.ones((21,21),np.uint8))*255
        try: cc,Q=cv2.findTransformECC(g(TT),g(one_),np.eye(2,3,dtype=np.float32),cv2.MOTION_AFFINE,(3,200,1e-6),mm,3)
        except cv2.error as e: cc,Q=0,np.eye(2,3,dtype=np.float32)
        I_=cv2.invertAffineTransform(Q); I_[0,1]=I_[1,0]=0; print(p,a,'fits %.3f'%cc,'scale',round(float(I_[0,0]),3),round(float(I_[1,1]),3),'moved',I_[:,2].round(1),'of',len(own),'different',len(I),'ground',mid_,sole-6); M=(np.vstack([I_,[0,0,1]])@np.vstack([M,[0,0,1]]))[:2].astype(np.float32); two=warp(pre(D[0]),M,(W,H)); K,b_,b1=colours(straight(TT),straight(two)); O=[]
        for d in D: q=straight(warp(pre(d),M,(W,H))); O.append(np.dstack([(q[...,:3]@K[:,:3].T+K[:,3]).clip(0,255),np.where(q[...,3]<6,0,q[...,3])]).round().astype(np.uint8))
        O=np.stack(O); al=O[...,3].max(0)>0; ys,xs=np.nonzero(al); x0,y0,x1,y1=max(0,xs.min()-8),max(0,ys.min()-8),min(W,xs.max()+9),min(H,ys.max()+9); O=O[:,y0:y1,x0:x1]
        # where everything is: he does not leave his place
        d=O[0][...,3]>127; ys,xs=np.nonzero(d); top=ys.min(); low_=ys.max()+1; tall=low_-top; X=lambda v:(v+x0-450)/FX; Y=lambda v:(v+y0-740)/FY; hx=np.nonzero(d[top+int(.05*tall):top+int(.12*tall)].any(0))[0]; head=(X((hx.min()+hx.max())/2),Y(top+.095*tall)); r=d[low_-int(.05*tall):low_].any(0); s=np.nonzero(r)[0]; g=np.split(s,np.nonzero(np.diff(s)>2)[0]+1); g=[q for q in g if len(q)>18]; g=[g[0],g[-1]] if len(g)>1 else [s[:len(s)//2],s[len(s)//2:]]; J=np.zeros((34,3),np.float32); J[33,:2]=head
        for side,q in ((1,g[0]),(0,g[1])): # his left foot is the one on the right
            u,v=X(q.min()),X(q.max()); yy=Y(np.nonzero(d[:,q].any(1))[0].max()+1); hip=(u+v)/2*.45; J[23+side,:2]=(hip,Y(top+.52*tall)); J[25+side,:2]=((u+v)/2*.8,Y(top+.735*tall)); J[27+side,:2]=(u+(v-u)*.72,yy-34); J[29+side,:2]=(v-4,yy-6); J[31+side,:2]=(u+8,yy-6)
        np.savez_compressed(D_+'out/act_%ssuit_foot%d.npz'%(p,film),D=O,J=np.repeat(J[None],len(O),0),box=np.int32((x0-450,y0-740,x1-450,y1-740)),t=np.array(I,float),ground=np.float32((mid_,sole-6)))
MAP={725:[('lowsuit_foot1',0),('lowsuit_foot2',0)],726:[('lowsuit_foot2',25)],727:[('lowsuit_foot1',48)],728:[('lowsuit_foot1',5)],729:[('lowsuit_foot1',9)],730:[('lowsuit_foot1',12)],731:[('lowsuit_foot1',16)],732:[('lowsuit_foot1',25)],
 716:[('brinksuit_foot2',0)],717:[('brinksuit_foot2',0)],718:[('brinksuit_foot2',6)],719:[('brinksuit_foot2',7)],720:[('brinksuit_foot2',24)],721:[('magsuit_foot2',0)],722:[('magsuit_foot2',18)],723:[('magsuit_foot2',24)],724:[('magsuit_foot2',35)]}
def make():
    import acttakes; need={}
    for L in MAP.values():
        for c,n in L: need.setdefault(c,set()).add(n)
    for c in need: acttakes.make(c,need[c])
    table_()
def table_():
    A,P=load(); T=[]; place={}
    for q in P:
        if q['costume'] in (41,42,43):
            for a in q['parts']: place[a[0]]=a[1:3]
    for a,L in MAP.items():
        who=716 if a<721 else 721 if a<725 else 725; m=int(who==716); g=np.load(D_+'out/act_%s.npz'%L[0][0])['ground']; w0=A[who][0]; gx,gy=place[who][0]+((w0-g[0]) if m else g[0])/8,place[who][1]+g[1]/8; x,y=(gx-place[a][0])*8,(gy-place[a][1])*8
        T.append(dict(art=a,does=3,person={725:3,716:4,721:5}[who],sight=1,mirrored=m,base=-1,w=A[a][0],at=(x,y),above=-1.,rim=[],moments=[(c,int(np.load(D_+'t/act/%s.npz'%c)['new'][n]),m,x,y,0.) for c,n in L]))
    pickle.dump(T,open(D_+'match/foot.pkl','wb')); print([(t['art'],round(t['at'][0]),round(t['at'][1]),t['moments'][0][:2]) for t in T])
if __name__=='__main__':
    if sys.argv[1]=='make': make()
    if sys.argv[1]=='cut': one(1); one(2)
