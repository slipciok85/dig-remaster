# the place without the arm, as indices of the palette: the room with the empty rail put in
import numpy as np,pickle
from room import room as board
R=pickle.load(open('/home/claude/work/objs/o.pkl','rb'))
def back(vehicle=False):
    b=board(2).astype(int).copy()
    for k in ((940,) if vehicle else (940,42)):
        x,y,q=R[(2,k,'IM01')][:3]; q=np.asarray(q); print(k,x,y,q.shape) if __name__=='__main__' else 0; h,w=q.shape; s=b[y:y+h,x:x+w]; o=q!=5
        s[o[:s.shape[0],:s.shape[1]]]=q[:s.shape[0],:s.shape[1]][o[:s.shape[0],:s.shape[1]]]
    return b
if __name__=='__main__':
    import cv2; from frames import roompal; P=roompal(2); b=back(); print(b.shape); q=R[(2,940,'IM01')][2]; print(np.unique(q,return_counts=True)[0][:10], np.bincount(q.ravel()).argmax())
    cv2.imwrite('/tmp/v.png',cv2.resize(P[b.clip(0,255)][:200,60:380],None,fx=4,fy=4.8,interpolation=cv2.INTER_NEAREST)[...,::-1])
