"python3 seeheads.py out.png step cols [people] [first part of parts] : the drawings with another head"
from bake import *
if __name__=='__main__':
    O=pickle.load(open('/dev/shm/m/bake.pkl','rb')); T=Takes(); out,st,cols=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); who=eval(sys.argv[4]) if len(sys.argv)>4 else range(6); k=eval(sys.argv[5]) if len(sys.argv)>5 else (0,1); L=[]
    for i in sorted(O):
        if T.T[i]['person'] not in who: continue
        J=sorted(O[i][0]); L+=[(i,j) for q,j in enumerate(J) if q%st==min(1,st-1,len(J)-1)%st]
    L=L[len(L)*k[0]//k[1]:len(L)*(k[0]+1)//k[1]]; I=sheet([cv2.resize(pair(i,j,O[i][0][j],False),None,fx=.8,fy=.8,interpolation=cv2.INTER_AREA) for i,j in L],cols); cv2.imwrite(out,I[...,::-1]); print(I.shape,len(L))
