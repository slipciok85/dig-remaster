import numpy as np,cv2,pickle
R=64772
def movie(n): a=np.memmap(f'/home/claude/work/intro/dump_{n}.raw',np.uint8,'r'); return a.reshape(-1,R)
def pic(M,i): r=np.asarray(M[i]); return r[4:772].reshape(256,3)[r[772:].reshape(200,320)][...,::-1].copy()
def cuts(M):
    p=None; C=[0]; D=[]
    for i in range(len(M)):
        q=cv2.resize(pic(M,i),(80,50),interpolation=cv2.INTER_AREA).astype(np.float32); D.append(0 if p is None else float(np.abs(q-p).mean())); p=q
    D=np.array(D)
    for i in range(1,len(D)):
        near=np.median(D[max(0,i-6):i+7])
        if D[i]>9 and D[i]>4*near+3: C.append(i)
    return C,D
if __name__=='__main__':
    for n in ('sq1','pigout'):
        M=movie(n); C,D=cuts(M); print(n,len(M),len(C),C); pickle.dump((C,D),open(n+'.cuts','wb')); T=[]
        for a,b in zip(C,C[1:]+[len(M)]):
            for i in ([(a+b)//2] if b-a<50 else [a+(b-a)//6,(a+b)//2,b-1-(b-a)//6]):
                q=pic(M,i); cv2.putText(q,f'{a}-{b} {i}',(4,12),0,.42,(0,255,255),1); T.append(q)
        k=8; T+=[T[0]*0]*(-len(T)%k); 
        for s in range(0,len(T),k*8): cv2.imwrite(f'/tmp/{n}_{s//(k*8)}.jpg',np.vstack([np.hstack(T[i:i+k]) for i in range(s,min(s+k*8,len(T)),k)]),[1,80])
        print(len(T))
