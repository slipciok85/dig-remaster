"""the animals of the two sheets, each by itself: python3 cutrat.py sheet9.jpg sheet18.jpg -> rats.npz (premultiplied), look: /tmp/rats.jpg"""
import sys,os,numpy as np,cv2
from scipy import ndimage as nd
def animals(f):
    a=cv2.imread(f)[...,::-1].astype(np.float32); h,w=a.shape[:2]; g=cv2.GaussianBlur(a,(0,0),1.2)
    # the ground: flat, a little darker towards its corners
    s=cv2.resize(a,(w//10,h//10),interpolation=cv2.INTER_AREA); Y,X=np.mgrid[:s.shape[0],:s.shape[1]]; X=X/s.shape[1]-.5; Y=Y/s.shape[0]-.5; F=np.stack([np.ones_like(X),X,Y,X*X,Y*Y,X*Y,X**4,Y**4],-1).reshape(-1,8); m=np.ones(len(F),bool); c=s.reshape(-1,3)
    for _ in range(12): k=np.linalg.lstsq(F[m],c[m],rcond=None)[0]; r=np.abs(c-F@k).max(1); m=r<max(3.,np.percentile(r[m],80))
    Y,X=np.mgrid[:h,:w]; X=X/w-.5; Y=Y/h-.5; bg=(np.stack([np.ones_like(X),X,Y,X*X,Y*Y,X*Y,X**4,Y**4],-1)@k).astype(np.float32)
    d=np.abs(g-bg).max(-1); far=d>9; far=nd.binary_closing(far,np.ones((5,5))); out=~far; l,n=nd.label(out); edge=np.unique(np.r_[l[0],l[-1],l[:,0],l[:,-1]]); big=[i for i,c_ in enumerate(np.bincount(l.ravel())) if i and c_>220]; ground=np.isin(l,[i for i in big if i in edge or i]) # holes between the legs are ground as well
    body=~ground; body=nd.binary_opening(body,np.ones((3,3))); l,n=nd.label(nd.binary_dilation(body,np.ones((9,9)))); O=[]
    for i,sl in enumerate(nd.find_objects(l),1):
        q=body[sl]&(l[sl]==i)
        if q.sum()<9000: continue
        y0,x0=max(0,sl[0].start-6),max(0,sl[1].start-6); y1,x1=min(h,sl[0].stop+6),min(w,sl[1].stop+6); m=(body&(l==i))[y0:y1,x0:x1]; c=a[y0:y1,x0:x1]; b=bg[y0:y1,x0:x1]
        # soft edge: how much of the ground is still in a point near the outline
        sure=nd.binary_erosion(m,iterations=3); dist=nd.distance_transform_edt(m); al=np.clip(dist/2.6,0,1); near=nd.distance_transform_edt(~sure,return_indices=True)[1]; fg=c[near[0],near[1]]; t=((c-b)*(fg-b)).sum(-1)/np.maximum(((fg-b)**2).sum(-1),60.); al=np.where(sure,1,np.where(m,np.clip(np.maximum(t,al*.0),0,1),0)); al=cv2.GaussianBlur(al.astype(np.float32),(0,0),.7); col=np.where(sure[...,None],c,fg); O.append((x0,y0,np.dstack([col*al[...,None],al*255]).astype(np.float32)))
    O.sort(key=lambda o:(round((o[1]+o[2].shape[0]/2)/(h/3)-.5),o[0])); return O
if __name__=='__main__':
    A={}; T=[]
    for s,f in enumerate(sys.argv[1:]):
        L=animals(f); print(f,len(L),[(o[0],o[1],o[2].shape[1],o[2].shape[0]) for o in L])
        for i,o in enumerate(L): A['%d'%(s*9+i+1)]=o[2]; r=o[2][...,:3]+np.float32((60,130,70))*(1-o[2][...,3:]/255.); r=cv2.resize(r,None,fx=.7,fy=.7,interpolation=cv2.INTER_AREA).clip(0,255).astype(np.uint8)[...,::-1].copy(); cv2.putText(r,str(s*9+i+1),(4,22),0,.8,(0,255,255),2); T.append(r)
    np.savez_compressed('/home/claude/work/rodent/rats.npz',**A); W=max(t.shape[1] for t in T); H=max(t.shape[0] for t in T); T=[np.pad(t,((0,H-t.shape[0]),(0,W-t.shape[1]),(0,0))) for t in T]; T+=[T[0]*0]*(-len(T)%3); cv2.imwrite('/tmp/rats.jpg',np.vstack([np.hstack(T[i:i+3]) for i in range(0,len(T),3)]),[1,88])
