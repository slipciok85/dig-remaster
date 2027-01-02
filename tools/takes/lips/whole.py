"""python3 whole.py parts.pkl out.pkl : how much the whole face of every drawing is that of the standing one (0..1), with its own way to it"""
from parts import *
def one(a):
    i,r=a; T=Takes(); t=T.T[i]; n=t['n']; p=t['person']; P=Stand(T,p); F=Film(T,t); cc=np.zeros(n); A=np.zeros((n,2,3),np.float32); last=None
    for j in range(n):
        c=[max(r['cand'][b][j],key=lambda q:q[1]) for b in (2,0) if r['cand'][b][j]]; best=(-1,None)
        for q in c[:2]+([last] if last else []):
            v=q[0] if len(q)>3 else q[0]; w=fit(P.gray[v],F,j,q[2],P.mask[v])
            if w[0]>best[0] and okay(w[1][:2],P.m[v][:2]): best=(w[0],w[1],v)
            if best[0]>.97: break
        cc[j]=max(0,best[0]); last=None
        if best[1] is not None: A[j]=best[1][:2]; last=(best[2],0,best[1]) if best[0]>.9 else None
    return i,cc,A
if __name__=='__main__':
    O=pickle.load(open(sys.argv[1],'rb'))
    with mp.Pool(2,maxtasksperchild=8) as Q: R={i:(c,A) for i,c,A in Q.imap_unordered(one,sorted(O.items(),key=lambda q:-q[1]['n']))}
    pickle.dump(R,open(sys.argv[2],'wb')); print(len(R))
