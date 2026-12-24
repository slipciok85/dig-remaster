# ground line of every pixel: the disparity of a floor is linear in the screen line
import pickle,cv2,numpy as np
from rooms import load
def guided(I,p,r,eps):
    b=lambda a:cv2.blur(a,(2*r+1,2*r+1)); mI,mp=b(I),b(p); a=(b(I*p)-mI*mp)/(b(I*I)-mI*mI+eps); c=mp-a*mI; return b(a)*I+b(c)
def floor_mask(r):
    m=np.zeros(r['z'].shape,np.uint8)
    for b in r['boxes'][1:]:
        if (b[:8]<-1000).any() or (b[:8]>3000).any() or b[8]&0x80: continue
        cv2.fillPoly(m,[b[:8].reshape(4,2)],1); cv2.polylines(m,[b[:8].reshape(4,2)],True,1,2)
    return m>0
def geometry(k,r,d):
    im=r['img'].astype(np.float32)/255; g=im.mean(2); h=im.shape[0]
    d=np.clip(guided(g,d.astype(np.float32),3,3e-3),d.min(),d.max())
    m=floor_mask(r); yy,xx=np.mgrid[0:h,0:r['w']].astype(np.float32); q=np.ptp(d)+1e-6; info={}
    use=m&(r['z']==0) if (m&(r['z']==0)).sum()>200 else m
    n=int(use.sum()); a=b=None
    if n>60:
        Y,D=yy[use],d[use]; w=np.ones(n)
        for _ in range(6):
            A=np.stack([Y,np.ones(n)],1); s=np.linalg.lstsq(A*w[:,None],D*w,rcond=None)[0]; e=D-A@s; w=1/np.sqrt(1+(e/(np.median(abs(e))*1.5+1e-3*q))**2)
        a,b=s; info['spread']=float(np.ptp(np.percentile(Y,[3,97]))); info['err']=float(np.median(abs(e))/max(a,1e-9))
    typ=q/h                              # slope if the depth range went once over the picture
    ok=a is not None and info['spread']>14 and typ*.5<a<typ*4
    if not ok:                             # hardly any floor: usual slope, through what floor there is
        a2=typ*1.3; 
        if n>60: b=float(np.median(d[use]-a2*yy[use]))
        else: lo=yy>h-35; b=float(np.percentile(d[lo]-a2*yy[lo],30))
        a=a2
    G=(d-b)/a; G=np.maximum(G,yy)          # nothing lies below the floor
    G=np.minimum(G,h+130); far=(d-d.min())/q; info.update(a=a/typ,ok=ok,n=n)
    return G.astype(np.float32),far.astype(np.float32),m,info
if __name__=='__main__':
    R=load(); D=pickle.load(open('da.pkl','rb')); out={}
    for k,r in sorted(R.items()):
        G,far,m,i=geometry(k,r,D[k]); out[k]=(G,far,m); H=G-np.mgrid[0:r['img'].shape[0],0:r['w']][0]
        print(k,r['w'],'fit' if i['ok'] else 'GUESS','slope %.2f spread %.0f err %.1f'%(i['a'],i.get('spread',0),i.get('err',0)),'height on floor %.1f'%(np.median(H[m]) if m.any() else -1))
    pickle.dump(out,open('geo.pkl','wb'))
