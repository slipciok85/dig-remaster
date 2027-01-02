"python3 left.py out.png step cols people [first parts] : drawings that are neither exact nor held nor replaced"
from strip import *
O=pickle.load(open('/dev/shm/m/bake.pkl','rb')); D={f['id']:f for f in pickle.load(open('faces.pkl','rb'))}; T=Takes(); out,st,cols=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); who=eval(sys.argv[4]); part=eval(sys.argv[5]) if len(sys.argv)>5 else (0,1)
def rest(i):
    R,ex,he=O[i]; n=T.T[i]['n']; ex=np.asarray(ex); he=np.asarray(he)
    e=ex if ex.dtype==bool else np.isin(np.arange(n),ex); h=he if he.dtype==bool else np.isin(np.arange(n),he); return [j for j in range(n) if not e[j] and not h[j] and j not in R]
def one(a):
    i,J=a; T_=Takes(); t=T_.T[i]; F=Film(T_,t); r=heads(T_,t,F,D[i],J,1,None,0,False,w=60,up=66,down=58)
    for z in r: cv2.putText(z,str(i),(3,z.shape[0]-4),0,.4,(255,255,0),1,cv2.LINE_AA)
    return r
if __name__=='__main__':
    L=[(i,rest(i)) for i in sorted(O) if T.T[i]['person'] in who]; print('left',sum(len(j) for _,j in L),'films',sum(len(j)>0 for _,j in L)); L=[(i,j[min(st//2,len(j)-1)::st]) for i,j in L if j]; L=L[len(L)*part[0]//part[1]:len(L)*(part[0]+1)//part[1]]
    with mp.Pool(2) as Q: R=Q.map(one,L,chunksize=4)
    Z=[z for r in R for z in r]; S=sheet(Z,cols); cv2.imwrite(out,S[...,::-1]); print(S.shape,len(Z))
