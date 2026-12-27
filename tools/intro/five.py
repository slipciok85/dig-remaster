"the name of the game: the network breaks such thin dark letters, so its picture is only used where it keeps to the old one"
from render import *
name,a,b,_=PLAN[5]; f='part/05_%04d'%a; p=writer(f)
def one(i): old=smooth(lowpic(name,i)).astype(np.float32); q=soft(name,i,old); o=cv2.resize(old,(W,H),interpolation=cv2.INTER_CUBIC); o+=(o-bl(o,3))*.8; return (q*.35+o*.65).clip(0,255)
q=one(a)
for i in range(a,b): n=one(min(i+1,b-1)); p.stdin.write(q.astype(np.uint8).tobytes()); p.stdin.write(((q+n)/2).astype(np.uint8).tobytes()); q=n
done(p,f)
