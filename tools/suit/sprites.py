# The space suits of the HD style: cuts the painted sheets into views. -> sprites.pkl {(who,view,state): RGBA float premultiplied, upright, natural size}
import cv2,numpy as np,pickle
def cut(fn,like=None):
    a=cv2.imread(fn,-1).astype(np.float32); own=a[...,3]/255 if a.shape[2]==4 else None; a=a[...,2::-1].copy()
    if own is not None: a=a*own[...,None]+np.float32([0,192,64])*(1-own[...,None])
    c0=a[4:14,4:14].reshape(-1,3).mean(0); white=c0.min()>200
    if white: d=np.abs(a-c0).max(2); print('white',c0); bg=(d<9).astype(np.uint8); n,l=cv2.connectedComponents(bg,connectivity=4); edge=set(np.r_[l[0],l[-1],l[:,0],l[:,-1]])-{0}; al=1-np.isin(l,list(edge)).astype(np.float32); al=cv2.GaussianBlur(al,(0,0),.7)
    else: g=a[...,1]-np.maximum(a[...,0],a[...,2]); al=np.clip(1-(g-30)/90,0,1)
    solid=(al>.5).astype(np.uint8); n,l,st,_=cv2.connectedComponentsWithStats(solid,connectivity=8); big=[i for i in range(1,n) if st[i,4]>9000]; big.sort(key=lambda i:st[i,0]); assert len(big)==5,(fn,len(big))
    out=[]
    for i in big:
        x,y,w,h=st[i,:4]; x-=2;y-=2;w+=4;h+=4; m=(l[y:y+h,x:x+w]==i).astype(np.uint8); cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); full=np.zeros_like(m); cv2.drawContours(full,cs,-1,1,-1)
        # green that is seen through the glass of the helmet is glass; between legs and arms it is nothing
        c=a[y:y+h,x:x+w].copy(); A=al[y:y+h,x:x+w].copy(); hole=((full>0)&(m==0)).astype(np.uint8); hn,hl,hs,_=cv2.connectedComponentsWithStats(hole)
        G=c[...,1]-np.maximum(c[...,0],c[...,2]); lum=c@np.float32([.3,.5,.2]); glass=np.zeros_like(m)
        for k in range(1,hn):
            if hs[k,1]+hs[k,3]/2<h*.24 and hs[k,4]>25: glass|=(hl==k).astype(np.uint8)
        top=(np.arange(h)<h*.26)[:,None]; tint=(G>8)&top&(full>0); t=np.clip(G/70,0,1)[...,None]*tint[...,None]
        shine=np.clip((np.minimum(c[...,0],c[...,2])-90)/120,0,1)[...,None]; c=c*(1-t)+(np.float32([52,62,88])*(1-shine)+np.float32([190,205,225])*shine)*t; A=np.where(glass>0,1,A); A=np.where(tint,1,A)
        c[...,1]=np.minimum(c[...,1],np.maximum(c[...,0],c[...,2])+4); A=A*cv2.GaussianBlur((cv2.dilate(full,np.ones((3,3)))).astype(np.float32),(0,0),.5)
        out.append(np.dstack([c*A[...,None],A*255]))
    return out
S={}
for who in('low','mag','brink'):
    base=cut(who+'.png')
    for st,f in((0,''),(1,'_open'),(2,'_blink')):
        v=cut(who+f+'.png') if f else base
        for i in range(5):
            if st and i>2: continue
            q=v[i]; b=base[i]
            if q.shape!=b.shape: q=cv2.resize(q,(b.shape[1],b.shape[0]),interpolation=cv2.INTER_AREA)
            if st: # only mouth and eyes come from the other sheets
                h,w=b.shape[:2]; d=np.abs(q-b)[...,:3].max(2); d[int(h*.25):]=0; d=cv2.GaussianBlur(d,(0,0),1.5); m=cv2.dilate((d>22).astype(np.uint8),np.ones((5,5),np.uint8)); n,l,s,_=cv2.connectedComponentsWithStats(m); m=np.isin(l,[k for k in range(1,n) if s[k,4]>90]).astype(np.float32); m=cv2.GaussianBlur(m,(0,0),1.2)[...,None]; q=b*(1-m)+q*m
            S[who,i,st]=q
for i,q in enumerate(cut('pose.png')): S['pose',i,0]=q
pickle.dump(S,open('sprites.pkl','wb')); print({k:v.shape for k,v in S.items() if k[2]==0})
bgc=np.float32([20,20,34]); H=440
def on(q): q=np.pad(q,((0,max(0,H-q.shape[0])),(0,max(0,250-q.shape[1])),(0,0)))[:H,:250]; return q[...,:3]+bgc*(1-q[...,3:]/255)
rows=[np.hstack([on(S[w,i,s]) for i in range(3) for s in range(3)]) for w in('low','mag','brink')]; rows.append(np.hstack([on(S['pose',i,0]) for i in range(5)]+[on(S['low',i,0]) for i in(3,4)]+[on(S['low',0,0]*0)]*2)); cv2.imwrite('/tmp/sp/z.jpg',cv2.resize(np.vstack(rows)[...,::-1].clip(0,255).astype(np.uint8),None,fx=.85,fy=.85,interpolation=3))
