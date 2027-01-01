"""film 41 shows Brink with his bandage; only the drawings that lead from how he stands and back to it still have the hand: python3 hurt.py"""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2,os,shutil,stump
O='/home/claude/work/drawn/out/'
def hand(q,j,b):
    "is there a hand at the end of his forward arm?"
    R,_=stump.spots(q,(j[33,0]*1.10-b[0],j[33,1]*1.15-b[1])); e=np.array([j[16,0]*1.10-b[0],j[16,1]*1.15-b[1]]); return [r for r in R if np.hypot(*(r[0]-e))<48]
for k in (0,1,2):
    f=O+'act_brink_slant41.%d.npz'%k; keep=O+'act_brink_slant41.%d.film.npz'%k
    if not os.path.exists(keep): shutil.copy(f,keep)
    z=dict(np.load(keep)); D,J,b=z['D'].copy(),z['J'],z['box']; n=len(D)
    for i in (0,n-1):
        A,C,good,F=stump.cut(D[i:i+1],J[i:i+1],b,1,'slant'); x,y=C[0]; h,w=D[i][y:y+stump.H,x:x+stump.W].shape[:2]; D[i][y:y+stump.H,x:x+stump.W]=A[0,:h,:w]; print(k,i,'bandage at',C[0]+b[:2],bool(good[0]))
    # between how he stands and the film there was a mixture of both
    a=1; e=n-2
    skin=lambda i:int(stump.skin(D[i])[int(-b[1]-400):int(-b[1]-180), :int(D.shape[2]*.5)].sum())
    m=[bool(hand(D[i],J[i],b)) for i in range(n)]; 
    while a<6 and m[a]: a+=1
    while e>n-8 and m[e]: e-=1
    print('   his hand is still there in',[i for i in range(n) if m[i]][:20],'-> first',a,'last',e)
    for i in range(1,a): D[i]=D[a]
    for i in range(e+1,n-1): D[i]=D[e]
    z['D']=D; np.savez_compressed(f,**z)
