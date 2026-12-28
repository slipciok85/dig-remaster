import sys; sys.path.insert(0,'/home/claude/work/py')
import torch, numpy as np, cv2, pickle, time
torch.set_num_threads(2); torch.set_grad_enabled(False)
M=torch.jit.load('/home/claude/work/models/film/film_net_fp32.pt',map_location='cpu').eval()
Z=3
def frame(q,box,pal,bg):
    x0,y0,x1,y1=box; px,on,x,y=q; f=np.tile(np.array(bg,np.uint8),(y1-y0,x1-x0,1)); a=np.zeros((y1-y0,x1-x0),np.uint8); r=f[y-y0:y-y0+px.shape[0],x-x0:x-x0+px.shape[1]]; r[on]=pal[px[on]]; a[y-y0:y-y0+px.shape[0],x-x0:x-x0+px.shape[1]]=on*255; return f,a
def big(im): return cv2.GaussianBlur(cv2.resize(im,None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC),(0,0),.8)
def flows(A,B):
    h,w=A.shape[:2]; H=(h+63)//64*64; W=(w+63)//64*64; p=lambda q:torch.from_numpy(np.pad(q,((0,H-h),(0,W-w),(0,0)),'edge')).permute(2,0,1)[None].float()/255
    d=M.debug_forward(p(A),p(B),torch.full((1,1),.5)); mid=d['image'][0][0].permute(1,2,0).clamp(0,1).mul(255).byte().numpy()[:h,:w]; f=d['forward_flow_pyramid'][0][0].permute(1,2,0).numpy()[:h,:w]; b=d['backward_flow_pyramid'][0][0].permute(1,2,0).numpy()[:h,:w]; return mid,f,b
def grid(f,b,h,w):
    'old -> new, in pixels of the game, one for every two of them'
    way=(f-b)*.5/Z; return cv2.resize(way,(w//2,h//2),interpolation=cv2.INTER_AREA)
def tween(A,Aa,B,Ba,way,t):
    'as the shader does it: A,B with their covers, all large'
    h,w=A.shape[:2]; W=cv2.resize(way,(w,h),interpolation=cv2.INTER_LINEAR)*Z; yy,xx=np.mgrid[0:h,0:w].astype(np.float32); s=lambda im,k:cv2.remap(im,xx+W[...,0]*k,yy+W[...,1]*k,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    a,b=s(A,-t),s(B,1-t); A_,B_=s(Aa,-t)/255,s(Ba,1-t)/255; ss=lambda e0,e1,v:(lambda u:u*u*(3-2*u))(np.clip((v-e0)/(e1-e0),0,1)); one=ss(.35,.65,np.abs(A_-B_)); st=float(t>=.5)
    ca=A_*((1-t)*(1-one)+(1-st)*one); cb=B_*(t*(1-one)+st*one); c=ss(.3,.7,ca+cb)*(1-one)+(A_ if t<.5 else B_)*one; o=ca/np.maximum(ca+cb,1e-4); d=np.sqrt((((a-b)/255)**2).sum(-1)); share=o+(ss(.46,.54,o)-o)*ss(.05,.16,d); share=np.where(o>=.996,1,share)[...,None]; return b*(1-share)+a*share,c
if __name__=='__main__':
    O,pic=pickle.load(open('/home/claude/work/side/ways.pkl','rb')); from shown import R; T=[]; rooms={258:88,130:44,218:78,101:32,54:20,239:91,202:75,133:44}
    for i,js in ((258,(3,20)),(218,(5,40)),(130,(4,)),(133,(20,)),(101,(30,90)),(239,(6,)),(202,(12,))):
        for j in js:
            a,b=O[i][j]; qa,qb=pic[i,a],pic[i,b]; x0=min(qa[2],qb[2])-6; y0=min(qa[3],qb[3])-6; x1=max(qa[2]+qa[1].shape[1],qb[2]+qb[1].shape[1])+6; y1=max(qa[3]+qa[1].shape[0],qb[3]+qb[1].shape[0])+6; x1+=(x1-x0)&1; y1+=(y1-y0)&1; pal=R[rooms[i]].pal; bg=(90,90,96)
            fa,ma=frame(qa,(x0,y0,x1,y1),pal,bg); fb,mb=frame(qb,(x0,y0,x1,y1),pal,bg); A,B=big(fa),big(fb); Aa,Ba=big(ma),big(mb); t0=time.time(); mid,f,b_=flows(A,B); t1=time.time()-t0; g=grid(f,b_,y1-y0,x1-x0); c,al=tween(A,Aa,B,Ba,g,.499); c2,al2=tween(A,Aa,B,Ba,g,.5)
            m=c*al[...,None]+np.array(bg)*(1-al[...,None]); print(i,j,A.shape,round(t1,1),'way',np.abs(g).max().round(1),flush=True); dff=np.abs(A.astype(int)-B).astype(np.uint8); T.append(np.hstack([A,mid,m.astype(np.uint8),B]))
    W=max(t.shape[1] for t in T); rows=[];cur=[];w=0
    for t in T:
        if w+t.shape[1]>1900 and cur: rows.append(cur);cur=[];w=0
        cur.append(np.pad(t,((0,4),(0,8),(0,0))));w+=t.shape[1]+8
    rows.append(cur); X=max(sum(t.shape[1] for t in r) for r in rows); O_=[]
    for r in rows: H=max(t.shape[0] for t in r); q=np.hstack([np.pad(t,((0,H-t.shape[0]),(0,0),(0,0))) for t in r]); O_.append(np.pad(q,((0,0),(0,X-q.shape[1]),(0,0))))
    cv2.imwrite('/home/claude/work/out/way.png',np.vstack(O_)[...,::-1])
