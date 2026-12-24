# depth of the high rooms, added to da.pkl
import pickle,numpy as np,cv2
from rooms import load
import da
R=load(); D=pickle.load(open('da.pkl','rb'))
def net(im):
    x=cv2.resize(im,(518,518),interpolation=cv2.INTER_CUBIC).astype(np.float32)/255; x=(x-[.485,.456,.406])/[.229,.224,.225]
    o=da.s.run(None,{da.n:x.transpose(2,0,1)[None].astype(np.float32)})[0].squeeze(); return cv2.resize(o,(im.shape[1],im.shape[0]),interpolation=cv2.INTER_AREA)
def windows(im,X,Y,w,h): # windows one after another, each fitted to what is there already
    H,W=im.shape[:2]; acc=np.zeros((H,W)); wt=np.zeros((H,W)); first=True
    for y in Y:
        for x in X:
            o=net(im[y:y+h,x:x+w])
            if not first:
                m=wt[y:y+h,x:x+w]>0; ref=(acc/np.maximum(wt,1e-6))[y:y+h,x:x+w][m]; a,b=np.polyfit(o[m],ref,1); a=np.clip(a,.4,2.5); b=np.median(ref-a*o[m]); o=a*o+b
            first=False; g=np.minimum(np.arange(w)+1,w-np.arange(w))[None]*np.minimum(np.arange(h)+1,h-np.arange(h))[:,None]/h; acc[y:y+h,x:x+w]+=o*g; wt[y:y+h,x:x+w]+=g
    return (acc/np.maximum(wt,1e-6)).astype(np.float32)
for k in(15,27,52,55,73,85,105):
    im=R[k]['img']; H,W=im.shape[:2]; D[k]=net(im) if W<=360 or k==27 else windows(im,(0,160,320),(0,),320,H); print(k,D[k].shape,flush=True)
im=R[88]['img']; b=windows(im[300:],(0,160,320,480),(0,),320,200); t=windows(im[:,480:],(0,),(0,150),320,350) if True else None
q=np.polyfit(t[300:].ravel(),b[:,480:].ravel(),1); full=np.full(im.shape[:2],b.min(),np.float32); full[300:]=b; m=np.clip((np.arange(500)-300)/60,0,1)[:,None]; u=t*q[0]+q[1]; full[:,480:]=u*(1-m)+full[:,480:]*m; D[88]=full
pickle.dump(D,open('da.pkl','wb'))
