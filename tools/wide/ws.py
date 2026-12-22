# overview of all places that may show water, with the painted sides
import sys,cv2,numpy as np,pickle; sys.path.insert(0,'../depth')
from rooms import load
import paint as p
R=load(); D=p.rooms(); C=pickle.load(open('maps.pkl','rb'))
def pic(k):
    if k in C:
        pal,ix=D[k]; w,l,r=C[k]; return np.concatenate([pal[l[:,:64]],pal[ix],pal[r[:,-64:]]],1).astype(np.uint8)
    im=R[k]['img'].astype(np.uint8); return np.pad(im,((0,0),(64,64),(0,0)))
if __name__=='__main__':
    V=[]
    for k in map(int,sys.argv[2:]):
        v=pic(k)[:200,:,::-1].copy(); W=v.shape[1]
        for x in range(0,W,20): cv2.line(v,(x,0),(x,5 if x%100 else 10),(255,255,255),1)
        for y in range(0,200,20): cv2.line(v,(0,y),(5 if y%100 else 10,y),(255,255,255),1)
        cv2.putText(v,str(k),(20,16),0,.5,(255,255,255),1); V.append(v)
    M=max(v.shape[1] for v in V); cv2.imwrite(sys.argv[1],np.vstack([np.pad(v,((0,4),(0,M-v.shape[1]),(0,0))) for v in V]))
