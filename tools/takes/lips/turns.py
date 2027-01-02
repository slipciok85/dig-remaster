from strip import *
D={f['id']:f for f in pickle.load(open('faces.pkl','rb'))}; T=Takes()
def one(i):
    T_=Takes(); t=T_.T[i]; F=Film(T_,t); f=D.get(i)
    if f is None: f=dict(m=np.zeros((t['n'],3,2,3)),sight=np.zeros((t['n'],3),int),share=np.zeros((t['n'],3),int),quiet=np.zeros(t['n'],int),gone=np.zeros(t['n']),lids=np.zeros(t['n'],int))
    st=3 if t['n']<40 else 5; r=heads(T_,t,F,f,range(0,t['n'],st),1,None,0,False,w=56,up=66,down=54)
    for z in r: cv2.putText(z,'%d %s'%(i,KIND[t['kind']]),(3,z.shape[0]-4),0,.36,(255,255,0),1,cv2.LINE_AA)
    return r
if __name__=='__main__':
    K=eval(sys.argv[2]); I=[t['id'] for t in T.T if t['kind'] in K and t['person']<3 and t['sight']<3]
    with mp.Pool(2) as Q: R=Q.map(one,I,chunksize=2)
    L=[z for r in R for z in r]; S=sheet(L,24); cv2.imwrite(sys.argv[1],S[...,::-1]); print(S.shape,len(L),len(I))
