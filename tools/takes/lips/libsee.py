import sys; sys.path.insert(0,'/home/claude/work/lips')
from bake import *
a=sys.argv; R=pickle.load(open((__import__('os').environ.get('LIB') or '/dev/shm/m/lib.pkl'),'rb')); st=int(a[2]); cols=int(a[3]); only=[int(z) for z in a[4:]]; L=[]
for i in sorted(R):
    if only and i not in only: continue
    J=sorted(R[i]); L+=[pair(i,j,R[i][j]) for j in J[st//2::st]]
    for z,j in zip(L[-len(J[st//2::st]):],J[st//2::st]): cv2.putText(z,str(R[i][j]['film']),(96,11),0,.37,(0,255,255),1,cv2.LINE_AA)
I=sheet(L,cols); cv2.imwrite(a[1],I[...,::-1]); print(I.shape,len(L))
