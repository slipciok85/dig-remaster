# the same, by the helmet alone and with more room; then k, dx, dy as smooth curves
from match60 import *
def helmet(d): return (int(np.interp(d,[0,45,90,135,180],[232,232,196,182,232])),int(np.interp(d,[0,45,90,135,180],[384,392,360,352,378])),int(np.interp(d,[0,45,90,135,180],[48,56,66,50,48])),int(np.interp(d,[0,45,90,135,150,180],[176,186,196,176,116,112])))
if __name__=='__main__':
    p=int(sys.argv[1]) if len(sys.argv)>1 else 3
    t=s.find(p,9,0)[0]; C,A=s.draw(t); bl=lambda a:cv2.GaussianBlur(a,(0,0),1.2); O=[bl(grey(place(C[j],A[j],t))) for j in range(41)]; TK=[(3,i) for i in range(0,60)]+[(2,i) for i in range(78,124)]; N={z:bl(greyp(onto(*z))) for z in TK}; out=[]
    for j in range(41):
        d=j*4.5; x0,x1,y0,y1=helmet(d); T=O[j][y0:y1,x0:x1]; m=cv2.GaussianBlur((np.abs(T-110)>12).astype(np.float32),(0,0),6)*0+1; sc=[]
        for z in (TK[:60] if d<=135 else TK[60:]):
            a,b=max(0,y0-30),max(0,x0-44); r=cv2.matchTemplate(N[z][a:y1+30,b:x1+44],T,cv2.TM_CCOEFF_NORMED); _,mx,_,loc=cv2.minMaxLoc(r); sc.append((mx,z[1],x0-b-loc[0],y0-a-loc[1]))
        q=np.array(sc); i=int(np.argmax(q[:,0])); lo,hi=max(0,i-3),min(len(q),i+4); c=np.polyfit(q[lo:hi,1],q[lo:hi,0],2); best=-c[1]/2/c[0] if c[0]<0 else q[i,1]; best=float(np.clip(best,q[lo,1],q[hi-1,1])); out.append((d,best,q[i,0],q[i,2],q[i,3])); print('%5.1f  k %.1f (%d)  %.3f  dx %d dy %d'%(d,best,q[i,1],q[i,0],q[i,2],q[i,3]))
    pickle.dump(out,open(W_+'match_%d.pkl'%p,'wb'))
