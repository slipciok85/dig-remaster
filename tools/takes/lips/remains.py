"""python3 remains.py : what is left of the old hair beside a new head -> list, and a sheet of the worst"""
import sys; A_=sys.argv; sys.argv=sys.argv[:1]
import takes; takes.Takes.__init__.__defaults__=('/dev/shm/m/takes_old.dat',6)
from compose import *
def bits(i,j,d,g,p):
    "how many pixels of the old hair are still there, apart from the new head"
    f=d['px'].astype(np.float32); c=d['c']; new=dil(head(f,p,c),5); yy_,xx_=np.mgrid[:f.shape[0],:f.shape[1]]; near=np.hypot(xx_-c[0],yy_-c[1])<125; old=dil(hair(g,p)>0,13); cl=dil(cloth(f,p),9); z=(f[...,3]>60)&old&~new&near&~cl
    r,gg,b,_=col(f); z&=(np.maximum(np.maximum(r,gg),b)<95) if p!=1 else True; z=cv2.morphologyEx(z.astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,2),np.uint8)); return int(z.sum())
def one_(a):
    i=a; R=pickle.load(open('/dev/shm/m/R/%d.pkl'%i,'rb')); T=Takes(); t=T.T[i]; F=Film(T,t); o=[]
    for j,d in R.items(): g=F.q[j][0].astype(np.float32).copy(); g[...,:3]*=g[...,3:]/255.; o.append((bits(i,j,d,g,t['person']),i,j))
    return o
if __name__=='__main__':
    H=pickle.load(open('/dev/shm/m/R/flags.pkl','rb')); W=[i for i in H if H[i][0]]
    with mp.Pool(2,maxtasksperchild=8) as Q: L=sorted([z for r in Q.imap_unordered(one_,sorted(W,key=lambda q:-len(H[q][0]))) for z in r],reverse=True)
    B={}
    pickle.dump(L,open('/dev/shm/m/remains.pkl','wb')); print(len(L),[sum(1 for z in L if z[0]>q) for q in (10,20,40,80,160)]); seen_={}; P=[]
    for n,i,j in L:
        if n<25: break
        if seen_.get(i,0)<4: seen_[i]=seen_.get(i,0)+1; B.setdefault(i,pickle.load(open('/dev/shm/m/R/%d.pkl'%i,'rb')) if i not in B else None); z=pair(i,j,B[i][j]); cv2.putText(z,'%d'%n,(100,z.shape[0]-4),0,.4,(0,255,255),1,cv2.LINE_AA); P.append(z)
    print({i:sum(1 for z in L if z[1]==i and z[0]>=25) for i in sorted({z[1] for z in L if z[0]>=25})}); I=sheet(P[:100],20); cv2.imwrite('/dev/shm/m/rem.png',I[...,::-1]); print(I.shape,len(P))
