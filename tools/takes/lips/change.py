"how fast the face itself changes from drawing to drawing, whatever way the head moves"
from follow import *
def chain(T,t,F,P,M0,v,a,b,d):
    "follows the face from drawing a on: list of (j, way to the face, how alike to the one before)"
    o=[]; m=A3(M0); prev=None; k=a
    for j in range(a+d,b,d):
        g=[prev@m] if prev is not None else []; cc,w=step(F,k,m[:2],j,P.mask[v],g[0] if g else None)
        if w is None or not okay(w[:2],P.m[v][:2]): break
        prev=w@np.linalg.inv(m); prev=(prev+np.eye(3))/2; m=w; o.append((j,m.copy(),cc)); k=j
    return o
if __name__=='__main__':
    B={f['id']:f for f in pickle.load(open('faces_exact.pkl','rb'))}; T=Takes()
    for z in sys.argv[1:]:
        i,n=[int(q) for q in z.split(':')]; t=T.T[i]; f=B[i]; F=Film(T,t); P=Stand(T,t['person']); on=f['share'][:,2]>0; a=0
        while a<t['n']-1 and on[a+1]: a+=1
        v=int(f['sight'][a,2]); C=chain(T,t,F,P,f['m'][a,2],v,a,min(t['n'],a+n),1); print(i,PEOPLE[t['person']],SIGHT[v],'good until',a,' '.join('%d:%.1f'%(j,1000*(1-c)) for j,_,c in C))
