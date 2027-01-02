"""python3 redo.py : compose.py once more for all heads out of other films -> /dev/shm/m/R/ID.pkl, and which drawings have changed by it -> changed.pkl"""
import sys; sys.argv=sys.argv[:1]
import takes; takes.Takes.__init__.__defaults__=('/dev/shm/m/takes_old.dat',6)
from compose import *
def again(i):
    p='/dev/shm/m/R/%d.pkl'%i; R=pickle.load(open(p,'rb')); L={j:d for j,d in R.items() if 'film' in d}; _,N=one((i,L)); ch=[]
    for j,d in N.items():
        a,b=R[j]['px'].astype(int),d['px'].astype(int)
        if a.shape!=b.shape or (np.abs(a-b).max(2)>40).sum()>25: ch.append(j); R[j]=d
    pickle.dump(R,open(p,'wb')); return i,ch
if __name__=='__main__':
    H=pickle.load(open('/dev/shm/m/R/flags.pkl','rb')); I=[]
    for i in H:
        if H[i][0] and any('film' in d for d in pickle.load(open('/dev/shm/m/R/%d.pkl'%i,'rb')).values()): I.append(i)
    with mp.Pool(2,maxtasksperchild=4) as Q: C=dict(Q.imap_unordered(again,sorted(I,key=lambda i:-len(H[i][0]))))
    C={i:c for i,c in C.items() if c}; pickle.dump(C,open('/dev/shm/m/changed.pkl','wb')); print({i:len(c) for i,c in C.items()})
    P=[]
    for i in sorted(C): R=pickle.load(open('/dev/shm/m/R/%d.pkl'%i,'rb')); st=max(1,len(C[i])//14); P+=[pair(i,j,R[j]) for j in sorted(C[i])[::st]]
    I=sheet(P[:120],20); cv2.imwrite('/dev/shm/m/redo.png',I[...,::-1]); print(I.shape,len(P))
