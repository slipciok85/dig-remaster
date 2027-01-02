"python3 worst.py out.png K cols per kinds [state] : of every film the drawings with new eyes or mouths that are the least certain"
from strip import *
W=pickle.load(open('whole.pkl','rb')); D={f['id']:f for f in pickle.load(open('faces.pkl','rb'))}; T=Takes(); out,K,cols,per=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); kinds=[int(k) for k in sys.argv[5].split(',')]; st=eval(sys.argv[6]) if len(sys.argv)>6 else None; L=[]; who=eval(sys.argv[7]) if len(sys.argv)>7 else range(6)
def one(i):
    t=T.T[i]; f=D[i]; on=(f['share'][:,1:].max(1)>60)|(f['quiet']>60); q=np.minimum(W[i][0],np.where(f['share'][:,2]>60,f['score'][:,2],1)); q=np.minimum(q,np.where(f['share'][:,1]>60,f['score'][:,1],1)); q=np.minimum(q,np.where(f['quiet']>60,f['score'][:,0],1)); q=np.where(on,q,9); I=[]
    for _ in range(per):
        j=int(q.argmin())
        if q[j]>1: break
        I.append(j); q[max(0,j-9):j+10]=9
    if not I: return []
    T_=Takes(); F=Film(T_,t); r=heads(T_,t,F,f,sorted(I),1,st,0,False,w=60,up=66,down=58)
    for z in r: cv2.putText(z,str(i),(3,z.shape[0]-4),0,.4,(255,255,0),1,cv2.LINE_AA)
    return r
if __name__=='__main__':
    I=[t['id'] for t in T.T if t['id'] in D and t['kind'] in kinds and t['person'] in who]
    with mp.Pool(2) as Q: R=Q.map(one,I,chunksize=4)
    L=[z for r in R for z in r]; S=sheet(L,cols); S=cv2.resize(S,None,fx=K,fy=K,interpolation=cv2.INTER_AREA) if K!=1 else S; cv2.imwrite(out,S[...,::-1]); print(S.shape,len(L),'films',len(I))
