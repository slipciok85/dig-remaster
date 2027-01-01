"""mouths and eyes: every face is put where that of the standing drawing is, and from there come a mouth a little open, wide open, round, and closed eyes
python3 mouths.py track low_front ... -> av1/<name>.<take>.face.npz ; python3 mouths.py sheet low_front /tmp/x.png"""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2,os
from scipy.ndimage import gaussian_filter1d as gf
FW,FH=128,140 # of a face, in pixels of the drawings; the head point of the tracker (the nose) lies at 64, 66
def pre(q): q=q.astype(np.float32); return np.dstack([q[...,:3]*q[...,3:]/255,q[...,3]])
def gray(q): return cv2.GaussianBlur((q[...,:3]@np.float32((.3,.5,.2))+(255-q[...,3])*.55)/255,(0,0),1.0).astype(np.float32)
def face(d,box,x,y,M=None):
    "the face of a drawing, its nose at (x, y) in pixels of the paintings; M: from the face of the standing one to this one"
    A=np.float32([[1,0,x*1.10-box[0]-FW/2],[0,1,y*1.15-box[1]-66]]); 
    if M is not None: A=(np.vstack([A,[0,0,1]])@np.vstack([M,[0,0,1]]))[:2].astype(np.float32)
    return cv2.warpAffine(pre(d),A,(FW,FH),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP)
def track(D,J,box,ref,rj):
    "for each drawing the way from the standing face to this one: n x 2 x 3 in pixels of the paintings from the nose of the standing one, and how well it fits"
    m=np.zeros((FH,FW),np.uint8); m[6:FH-22,10:FW-10]=255; m[78:112,34:94]=0; g0=gray(ref); out=[];q=[]; M=np.eye(2,3,dtype=np.float32)
    for i in range(len(D)):
        x,y=J[i,33,:2]; f=face(D[i],box,x,y); g=gray(f); best=None
        for start in (M,np.eye(2,3,dtype=np.float32)):
            try: cc,N=cv2.findTransformECC(g0,g,start.copy(),cv2.MOTION_AFFINE,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,60,1e-5),m,3)
            except cv2.error: continue
            if best is None or cc>best[0]: best=(cc,N)
            if cc>.95: break
        if best is None: best=(0.,np.eye(2,3,dtype=np.float32))
        M=best[1] if best[0]>.8 else np.eye(2,3,dtype=np.float32); q.append(best[0]); out.append(best[1])
    return np.array(out),np.array(q)
def takes_of(n):
    "idle, talk and the second talk of one of out/"
    z=np.load('out/%s.npz'%n); r={t:(z[t+'_D'],z[t+'_J']) for t in ('idle','talk','walk') if t+'_D' in z.files}; b=z['box']; f='out/%s_more.npz'%n
    if os.path.exists(f): y=np.load(f); r['talk2']=(y['talk2_D'],y['talk2_J'],y['box'])
    return r,b
if __name__=='__main__':
    if sys.argv[1]=='track':
        for n in sys.argv[2:]:
            R,b=takes_of(n); D,J=R['idle'][:2]; ref=face(D[0],b,*J[0,33,:2])
            for t,q in R.items(): M,c=track(q[0],q[1],q[2] if len(q)>2 else b,ref,J[0]); np.savez('av1/%s.%s.face.npz'%(n,t),M=M,cc=c); print(n,t,len(c),'fits: worst %.2f, a tenth below %.2f, half below %.2f'%(c.min(),np.percentile(c,10),np.median(c)),flush=True)
    if sys.argv[1]=='sheet':
        n=sys.argv[2]; R,b=takes_of(n); O=[]
        for t,q in R.items():
            z=np.load('av1/%s.%s.face.npz'%(n,t)); 
            for i in range(0,len(q[0]),int(sys.argv[4]) if len(sys.argv)>4 else 4):
                f=face(q[0][i],q[2] if len(q)>2 else b,*q[1][i,33,:2],z['M'][i]); f=f[...,:3]+np.float32((150,120,100))*(1-f[...,3:]/255); O.append(cv2.putText(f.clip(0,255).astype(np.uint8)[...,::-1].copy(),'%s%d'%(t[0]+t[-1:],i),(2,10),0,.35,(255,255,255),1))
        O+=[np.zeros_like(O[0])]*((-len(O))%16); cv2.imwrite(sys.argv[3],np.vstack([np.hstack(O[k:k+16]) for k in range(0,len(O),16)]))
