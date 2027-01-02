# the turn anew: body, chair and pack from the new film, 41 drawings for each person, laid where the old ones lay. stage 1: new_<p>.npz (premultiplied, canvas)
from paths import *
import rife,time
from cutsheet import cutgreen
G=np.float32([0,165,64])
def shift(q,dx,dy): return cv2.warpAffine(q,np.float32([[1,0,dx],[0,1,dy]]),(560,680),flags=cv2.INTER_CUBIC).clip(0,255) if dx or dy else q
def way(p):
    "angle -> drawing, each in its place"
    m=pickle.load(open(W_+'path_%d.pkl'%p,'rb')); K=[(0.,at(0,0)),(45.,at(0,113)),(90.,at(2,0)),(135.,at(3,1)),(180.,at(3,118))]
    use=[(1,f) for f in (3,5,7,9,11,13)]+[(0,f) for f in (99,101,103,105,107)]+[(3,f) for f in (9,11,13,15,17,19,21,23,25)]
    for z in use: a,dx,dy,c=m[z]; K.append((float(a),shift(at(*z),dx,dy)))
    for n,f in enumerate((105,103,101,99,97,95,93,91)): a=139.5+4.5*n; u=(a-135)/45; K.append((a,shift(at(2,f),16*u,-8*u)))
    K.sort(key=lambda q:q[0]); return K
def drawings(p):
    K=way(p); ang=[k[0] for k in K]; R=[]; gr=lambda q:(q[...,:3]+G*(1-q[...,3:]/255)).clip(0,255)
    for j in range(41):
        a=4.5*j; i=int(np.argmin([abs(v-a) for v in ang]))
        if abs(ang[i]-a)<.35: R.append(K[i][1]); continue
        h=next(n for n,v in enumerate(ang) if v>a); l=h-1; t=(a-ang[l])/(ang[h]-ang[l]); A,B=gr(K[l][1]),gr(K[h][1]); R.append(cutgreen(rife.mid(A,B,t).astype(np.float32),G))
    return np.stack(R),ang
if __name__=='__main__':
    from cutsheet import cutgreen
    for p in map(int,sys.argv[1:]):
        t0=time.time(); D,ang=drawings(p); np.savez_compressed('/dev/shm/t/new_%d.npz'%p,D=D.round().clip(0,255).astype(np.uint8)); print(p,D.shape,'%d s'%(time.time()-t0),[round(a) for a in ang])
