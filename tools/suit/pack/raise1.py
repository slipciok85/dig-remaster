# half from the front: the lamp and the middle box as high as in the other views, behind the helmet
from keys import *
M=F[3,1]; q,_=cross(np.load(W_+'new_1.npy')); h,w=q.shape[:2]; X0,Y0=240,112 # the corner of the enlarged picture that the numbers were read from
P=np.array([(0,56),(40,68),(100,98),(147,135),(184,175),(207,210),(227,255),(243,300),(253,350),(257,400),(256,450),(250,495),(237,545),(215,590)],float); ex=X0+P[:,0]/5+.4; ey=Y0+P[:,1]/5
yy=np.arange(h,dtype=float); ed=np.interp(yy,ey,ex); UP=15; BOT=Y0+452/5
o=q.copy(); xs=np.arange(w,dtype=float); top=int(Y0+40/5)
def over(d,s_): a=s_[...,3:]/255; return d*(1-a)+s_
lay=np.zeros_like(q) # the box, moved up, with what the helmet hid of it
for r in range(int(Y0+300/5)-UP,int(BOT)+1):
    a,b=Y0+318/5-UP,BOT; src=r+UP if r<a+18 else a+18+UP+(r-a-18)*(b-a-18-UP)/(b-a-18); src=min(src,BOT); i=int(src); f=src-i; row=q[i]*(1-f)+q[min(i+1,h-1)]*f; e=ed[i]+2.2; left=int(np.ceil(e)); c=row.copy()
    if src>Y0+322/5: c[:left+1]=row[left+1:left+4].mean(0)
    lay[r]=c
    if src<=Y0+322/5: lay[r]=lay[r]*0+np.float32((22,22,28,255))*((xs>ed[r]-1)&(xs<X0+361/5))[:,None]
k=np.clip((xs[None]-ed[:,None])/1.0+.3,0,1)*(yy[:,None]>top)*(yy[:,None]<BOT-.5)
# the lamp as seen from the side: whole, and round from everywhere
N=F[3,2]; q2=np.load(W_+'new_2.npy'); lx0,ly0=[int(round(v)) for v in un(N,354.5,80)]; lx1,ly1=[int(round(v)) for v in un(N,393.5,112.9)]; L=q2[ly0:ly1,lx0:lx1].copy(); cx2=un(N,374,0)[0]-lx0; cx=X0+264/5; by=Y0+318/5-UP # the foot of the lamp stands on the box
x=int(round(cx-cx2)); y=int(round(by-(ly1-ly0)))+1; lam=np.zeros_like(q); lam[y:y+L.shape[0],x:x+L.shape[1]]=L
new=over(lay,lam); o=q*(1-k[...,None])+new*k[...,None]; np.save(W_+'key_1.npy',o.astype(np.float32))
z=lambda k_:cv2.resize((k_[Y0:Y0+134,X0:X0+93,:3]+BG*(1-k_[Y0:Y0+134,X0:X0+93,3:]/255)).clip(0,255).astype(np.uint8)[...,::-1],None,fx=5,fy=5,interpolation=cv2.INTER_NEAREST); cv2.imwrite('/dev/shm/t/v1z.png',np.hstack([z(q),z(o)]))
