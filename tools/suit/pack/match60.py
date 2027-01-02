# which moment of the film shows him as far round as each of the 41 drawings of the old turn
from calib60 import *
def onto(k,i):
    q,x,y=fig(k,int(i)); M=np.float32([[1.3785,0,106.15-432.2*k+x*1.3785],[0,1.126,-33.0+y*1.126]]); return cv2.warpAffine(q,M,(560,680),flags=cv2.INTER_CUBIC).clip(0,255)
if __name__=='__main__':
    p=int(sys.argv[1]) if len(sys.argv)>1 else 3
    t=s.find(p,9,0)[0]; C,A=s.draw(t); O=[grey(place(C[j],A[j],t)) for j in range(41)]
    TK=[(3,i) for i in range(0,60)]+[(2,i) for i in range(80,124)]; N={z:greyp(onto(*z)) for z in TK}; res=[]
    bl=lambda a:cv2.resize(cv2.GaussianBlur(a,(0,0),1.5),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
    O=[bl(o) for o in O]; N={z:bl(n) for z,n in N.items()}
    for j in range(41):
        # the head and the chest, without the pack: what lies left of it
        xr={0:(230,385),45:(225,385),90:(195,352),135:(180,285),180:(195,410)}; d=j*4.5; x0=int(np.interp(d,[0,45,90,135,180],[230,225,195,180,195])); x1=int(np.interp(d,[0,45,90,135,180],[385,385,350,283,410])); y0,y1=(50,330) if d<150 else (60,420)
        T=O[j][y0//2:y1//2,x0//2:x1//2]; sc=[]
        for z in (TK[:60] if d<=135 else TK[60:]):
            r=cv2.matchTemplate(N[z][y0//2-8:y1//2+8,x0//2-8:x1//2+8],T,cv2.TM_CCOEFF_NORMED); _,m,_,loc=cv2.minMaxLoc(r); sc.append((m,z,(loc[0]-8)*-2,(loc[1]-8)*-2))
        sc.sort(reverse=True); res.append((d,sc[0][1],round(sc[0][0],3),sc[0][2:],sc[1][1],sc[2][1]))
    for r in res: print(r)
