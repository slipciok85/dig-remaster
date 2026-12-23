# sides of the cleft in the asteroid (painted with ElevenLabs), and of the handheld: colours that do not change with its pictures
import sys; sys.path[:0]=['/tmp/st','/home/claude/work/wide','/home/claude/work/depth']
import os; os.chdir('/home/claude/work/wide')
import numpy as np,cv2,pickle,struct,shutil,paint as p
def rd(f): d=open(f,'rb').read(); w,h=struct.unpack('<2i',d[:8]); a=np.frombuffer(d[784:],np.uint8).reshape(h,w); return p.Pal(np.frombuffer(d[16:784],np.uint8).reshape(256,3),a),a
B=64
if not os.path.exists('dump/10_0.raw'): shutil.copy('/tmp/dump/10_0.raw','dump/10_0.raw')
pal,a=rd('dump/10_0.raw'); h,w=a.shape; ix=(np.arange(h)[:,None]*1024+np.arange(w)[None]).astype(np.int32)
P=cv2.imread('room10_eleven.png')[...,::-1].astype(np.float32); H,W=P.shape[:2]
# rows of the painting that are as bright as the rows of the room, in order from top to bottom
def side(right):
    f=ix if right else ix[:,::-1].copy(); edge=pal[f[:,-50:-2]].astype(np.float32); x0=20 if right else W-20-300
    Y=np.interp(np.arange(h),[0,45,160,230,300,h-1],[40,150,520,760,1000,H-8]).astype(np.float32); X=x0+np.linspace(0,300,B,False,dtype=np.float32)*.9
    if not right: X=X[::-1]
    big=cv2.GaussianBlur(P,(0,0),1.4); g=cv2.remap(big,np.tile(X[None],(h,1)),np.tile(Y[:,None],(1,B)),cv2.INTER_LINEAR)
    m=lambda q,s=61: cv2.GaussianBlur(q.mean(1,keepdims=True),(1,s),0)
    con=np.clip((edge.std((1,2))+4)/(g.std((1,2))+4),.5,1.3); con=cv2.GaussianBlur(con[:,None].astype(np.float32),(1,61),0)[...,None]
    q=(g-m(g))*con+m(edge); 
    n=np.arange(B)[None,:,None]/B; far=m(g,81)*np.minimum(1.,(m(edge,81).mean(-1,keepdims=True)+12)/(m(g,81).mean(-1,keepdims=True)+12)); q=q*(1-n*.5)+((g-m(g))*con+far)*n*.5
    y=p.join(pal,f,q.clip(0,255),reach=30); c=p.local(pal,f,y,easy=1.5); print('10',right,p.seam(pal,f,c)); return c
l,r=side(0),side(1); C=pickle.load(open('maps.pkl','rb')); C[10]=(w,np.ascontiguousarray(l[:,::-1]),r)
v=p.picture(pal,ix,C[10][1],r); cv2.imwrite('/tmp/a.png',cv2.resize(np.clip(v*1.5,0,255).astype(np.uint8),None,fx=2,fy=2,interpolation=0)[...,::-1])
# the handheld in space: the hand in its glove, another picture with other colours, kept as room 1079
C[79]=pickle.load(open('maps_before10.pkl','rb'))[79]
pal,a=rd('/tmp/dump/79_0.raw'); h,w=a.shape; black=int(a[2,2]); b=a.astype(np.int32); R=np.full((h,B),black,np.int32)
for x in range(B):
    for y in range(h):
        k=1.05*np.clip((130-y)/90,0,1)+.10; u=x if x<44 else 88-x; t=y-k*(x+u+2)
        R[y,x]=b[int(np.clip(t,0,h-1)),w-2-u] if t>=0 else black
C[1079]=(w,np.full((h,B),-1-black,np.int32),(-1-R).astype(np.int32)); pickle.dump(C,open('maps.pkl','wb'))
v=np.concatenate([pal.pal[np.full((h,64),black)],pal.pal[a],pal.pal[R]],1)[:200]; cv2.imwrite('/tmp/a.png',cv2.resize(v,None,fx=3,fy=3,interpolation=0)[...,::-1])
