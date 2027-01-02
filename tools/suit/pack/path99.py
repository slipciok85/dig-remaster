from paths import *
for p in (3,4,5):
    t=s.find(p,9,0)[0]; C,A=s.draw(t); bl=lambda a:cv2.GaussianBlur(a,(0,0),1.2); O=[bl(grey(place(C[j],A[j],t))) for j in range(41)]; m=pickle.load(open(W_+'path_%d.pkl'%p,'rb'))
    for z in ((0,101),(0,99),(0,97)):
        n=bl(greyp(at(*z))); sc=[]
        for j in range(12,24):
            x0,x1,y0,y1=helmet(j*4.5); r=cv2.matchTemplate(n[max(0,y0-30):y1+30,x0-44:x1+44],O[j][y0:y1,x0:x1],cv2.TM_CCOEFF_NORMED); _,c_,_,l=cv2.minMaxLoc(r); sc.append((c_,j,x0-(x0-44)-l[0],y0-max(0,y0-30)-l[1]))
        q=np.array(sc); i=int(np.argmax(q[:,0])); lo,hi=max(0,i-2),min(len(q),i+3); c=np.polyfit(q[lo:hi,1],q[lo:hi,0],2); b=-c[1]/2/c[0] if c[0]<0 else q[i,1]; b=float(np.clip(b,q[i,1]-1,q[i,1]+1)); r=(b*4.5,np.interp(b,q[:,1],q[:,2]),np.interp(b,q[:,1],q[:,3]),q[i,0]); print(p,z,[round(float(x),2) for x in r],[round(float(x),2) for x in q[:,0]])
        if z!=(0,101): m[z]=r
    pickle.dump(m,open(W_+'path_%d.pkl'%p,'wb'))
