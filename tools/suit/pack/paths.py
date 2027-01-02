# the way from the front to the back in drawings of the film, and how far round each of them is, by the helmet of the old drawings
from match61 import *
from distinct import col
A_=[(1,f) for f in (3,5,7,9,11,13)]; B_=[(2,f) for f in (3,5,7,9,11)]+[(0,f) for f in (101,103,105,107,109)]; C_=[(3,f) for f in (9,11,13,15,17,19,21,23,25)]
def at(k,i):
    "both frames of one drawing, on the canvas, premultiplied"
    return (onto(k,i)+onto(k,i-1))/2 if i>0 else onto(k,i)
if __name__=='__main__':
    for p in (3,4,5):
        t=s.find(p,9,0)[0]; C,A=s.draw(t); bl=lambda a:cv2.GaussianBlur(a,(0,0),1.2); O=[bl(grey(place(C[j],A[j],t))) for j in range(41)]; out={}
        for z in A_+B_+C_:
            n=bl(greyp(at(*z))); sc=[]; lim=(0,11) if z in A_ else (9,22) if z in B_ else (19,31)
            for j in range(*lim):
                x0,x1,y0,y1=helmet(j*4.5); r=cv2.matchTemplate(n[max(0,y0-30):y1+30,x0-44:x1+44],O[j][y0:y1,x0:x1],cv2.TM_CCOEFF_NORMED); _,m,_,l=cv2.minMaxLoc(r); sc.append((m,j,x0-(x0-44)-l[0],y0-max(0,y0-30)-l[1]))
            q=np.array(sc); i=int(np.argmax(q[:,0])); lo,hi=max(0,i-2),min(len(q),i+3); c=np.polyfit(q[lo:hi,1],q[lo:hi,0],2); b=-c[1]/2/c[0] if c[0]<0 else q[i,1]; b=float(np.clip(b,q[i,1]-1,q[i,1]+1)); out[z]=(b*4.5,np.interp(b,q[:,1],q[:,2]),np.interp(b,q[:,1],q[:,3]),q[i,0])
        pickle.dump(out,open(W_+'path_%d.pkl'%p,'wb')); print(p); [print('  ',n_,' '.join('%d/%d:%.0f(%d,%d)%.2f'%(z[0],z[1],*out[z]) for z in L)) for n_,L in (('A',A_),('B',B_),('C',C_))]
