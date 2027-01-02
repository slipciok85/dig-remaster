from claw import *
from rest60 import pack_
R,cc=pickle.load(open(W_+'claw.pkl','rb')); spr,off,M0=parts(); spr=squash(spr,54.5); off=OFF(off); t=s.T[412]; D=[]; lost=0; x=300+SH+t['x0']; y=620+t['y0']; h,w=t['h'],t['w']
for a in range(0,217,24):
    for i,o in zip(range(a,217),load(a,min(217,a+24))):
        q=straight(one(o,spr,off,M0,R[i])); z=np.zeros((h,w,4),np.uint8); z[:min(h,H-y)]=q[y:y+h,x:x+w]; D.append(z); lost=max(lost,int((q[...,3]>40).sum()-(z[...,3]>40).sum()))
b=[pack_(np.stack(D[k:k+12])) for k in range(0,217,12)]; pickle.dump(b,open(W_+'blocks_412.pkl','wb')); print(412,len(D),sum(len(v) for g in b for v in g),int(t['off'][-1]-t['off'][0]),'lost',lost)
