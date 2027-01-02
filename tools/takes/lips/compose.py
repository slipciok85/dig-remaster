"""compose.py : puts the heads of lib.pkl in again, with what belongs to the head kept apart from the clothes -> lib2.pkl"""
import sys; A_=sys.argv; sys.argv=sys.argv[:1]
from lib import *
def col(d): a=np.maximum(d[...,3:],1)/255.; c=d[...,:3]/a; return c[...,0],c[...,1],c[...,2],d[...,3]>150
def hair(d,p):
    r,g,b,o=col(d); m=((r<105)&(r>35)&(r>b+14)&(g<70)) if p==0 else ((r>150)&(g>95)&(b<g-45)&(r<245)&(r-g<95)) if p==1 else (np.maximum(np.maximum(r,g),b)<62); return cv2.morphologyEx((m&o).astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
def head(d,p,c):
    "skin and hair around c"
    r,g,b,o=col(d); m=(r>b+14)&~((b<60)&(r>140)&(g<115)&(r>g+70)&(p==2)); m|=((b>r+6)&(r>85)&(b<205)) if p==0 else (np.maximum(np.maximum(r,g),b)<62) if p==2 else False; m=(m&o).astype(np.uint8); m=cv2.morphologyEx(cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)),cv2.MORPH_OPEN,np.ones((5,5),np.uint8)); n,l=cv2.connectedComponents(m); y,x=np.mgrid[:m.shape[0],:m.shape[1]]; near=np.hypot(x-c[0],y-c[1])<30; k=np.bincount(l[near],minlength=n); k[0]=0; return l==k.argmax() if k.max()>0 else m>0
def mine(m,far):
    "his own hair: what hangs together with what is near"
    n,l=cv2.connectedComponents(m); k=np.unique(l[(far<60)&(m>0)]); return np.isin(l,k[k>0])
def dil(m,k): return cv2.dilate(m.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))>0
def one(a):
    i,R=a; T=Takes(); t=T.T[i]; p=t['person']; F=Film(T,t); S={}; out={}
    for j,d in R.items():
        key=(d['film'],d['k'])
        if key not in S: S[key]=crop(Film(T,T.T[key[0]]) if key[0]!=i else F,key[1])
        q,X0,Y0=S[key]; X,Y=d['x'],d['y']; g=F.q[j][0].astype(np.float32).copy(); g[...,:3]*=g[...,3:]/255.; IM=TR(-X0,-Y0)@d['Z']@TR(X,Y); b=cv2.warpAffine(q,IM[:2].astype(np.float32),(g.shape[1],g.shape[0]),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP); c=d['c']; pth,av,hi_=seam(g,b,c,np.full(144,40.),rout=78); w=cover(pth,c,g.shape[:2]); yy_,xx_=np.mgrid[:g.shape[0],:g.shape[1]]; far=np.hypot(xx_-c[0],yy_-c[1])
        new=dil(head(b,p,c),7); old=dil(mine(hair(g,p),far),11)&(far<(50 if i==404 else 125)); ct=dil(cloth(g,p),11)&~dil(hair(g,p)>0,7); empty=b[...,3]<40
        w=np.where(old&~new&(far<125)&(empty|(w>.5)),1.,w); w=np.where((g[...,3]<40)&~new,0.,w); own=(cloth(g,p)>0)&~new; w=np.where(own&(p==0),0.,w); b=np.where(ct[...,None],b+g*(1-b[...,3:]/255.),b)
        px=(g*(1-w[...,None])+b*w[...,None]).clip(0,255).round().astype(np.uint8); n_,l_,s_,_=cv2.connectedComponentsWithStats((px[...,3]>24).astype(np.uint8),connectivity=8); small=np.isin(l_,[q for q in range(1,n_) if s_[q,4]<90]); px[small|(px[...,3]<=10)]=0; out[j]=dict(d,px=px,av=av,hi=hi_)
    return i,out
if __name__=='__main__':
    R=pickle.load(open(A_[1],'rb'))
    with mp.Pool(2) as Q: O=dict(Q.imap_unordered(one,sorted(R.items(),key=lambda q:-len(q[1]))))
    pickle.dump(O,open(A_[2],'wb')); print(sum(len(v) for v in O.values()))
