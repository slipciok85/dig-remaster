"""how much the head of a drawing, without eyes and mouth, is that of the standing one: hair, brow, nose and the edge of the face tell where it is, whatever his eyes look like"""
from parts import *
def rim(P,p,v):
    "what is compared: the face and what is just around it, but neither his eyes nor his mouth"
    m=cv2.dilate(P.mask[v],np.ones((13,13),np.uint8)); m[:16]=0
    L=line_of(p,v); m[int(L[:,1].min()-5):int(L[:,1].max()+10),int(L[0,0]-3):int(L[-1,0]+6)]=0
    for q in BOX[PEOPLE[p],SIGHT[v]]: m[int(q[1]+1):int(q[3]),int(q[0]+1):int(q[2])]=0
    return m
def rimfit(P,F,j,v,M,mask): return fit(P.gray[v],F,j,M,mask)
if __name__=='__main__':
    W=pickle.load(open('whole.pkl','rb')); O=pickle.load(open('parts.pkl','rb')); T=Takes(); ims=[]
    for z in sys.argv[1:]:
        i,*J=[int(q) for q in z.split(':')]; t=T.T[i]; p=t['person']; P=Stand(T,p); F=Film(T,t); V=min(t['sight'],2); R={}
        for j in J:
            r=[]
            for v in ((V,) if V else (0,1)):
                if v not in R: R[v]=rim(P,p,v)
                c=[q for b in (2,0,1) for q in O[i]['cand'][b][j] if q[0]==v]; S=[A3(W[i][1][j])] if W[i][1][j].any() and v==V else []; S+=[q[2] for q in c]
                f=max([rimfit(P,F,j,v,s,R[v]) for s in S],key=lambda q:q[0],default=(-1,None)); r.append((v,round(float(f[0]),3)))
                if f[1] is not None and v==V:
                    a=on(F.face(j,f[1][:2])); b=on(P.face[v]); a[R[v]==0]=a[R[v]==0]//2; ims.append(np.hstack([b,on(F.face(j,f[1][:2])),a]))
            print(i,PEOPLE[p],SIGHT[V],j,'whole %.3f'%W[i][0][j],'rim',r)
    if ims: I=[ims[k:k+6] for k in range(0,len(ims),6)]; I[-1]+=[np.zeros_like(ims[0])]*(6-len(I[-1])); cv2.imwrite('/dev/shm/m/rim.png',np.vstack([np.hstack(r) for r in I])[...,::-1])
