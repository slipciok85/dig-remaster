import sys; sys.path.insert(0,'/tmp'); from fitspade import *
K=5; x0,y0,w,h=224.,400.,32,56
p=Plates('/home/claude/work/testdata/plates.dat'); X,Y=int((x0+64)*5),int(y0*5); P=p.image(15,(X,Y,X+w*K,Y+h*K))
F=cv2.imread('/tmp/f440.png').astype(np.float32); M=np.float32([[K/2.25,0,(-53.32-x0)*K],[0,K/2.7,(327.97-y0)*K]]); f=cv2.warpAffine(F,M,(w*K,h*K),flags=cv2.INTER_CUBIC)
sp=dict(spot=(258.4,444.8),x0=x0,y0=y0,w=w,h=h); al,a=alpha(8.,**sp); D=np.where(al[...,None]>.02,a/np.maximum(al[...,None],.02),0)
b=lambda v:cv2.GaussianBlur(v.astype(np.float32),(0,0),4); far=b((al>.01).astype(np.float32))<.02; rows=np.arange(h*K)[:,None]*np.ones(w*K); sky=far&(rows<34*K) # above his shadow
fb,Pb=b(f),b(P); C=[]
for c in range(3): C.append(np.polyfit(Pb[...,c][sky],fb[...,c][sky],1))
body=(cv2.erode((al>.98).astype(np.uint8),np.ones((5,5)))>0); Db=b(D*al[...,None])/np.maximum(b(al)[...,None],.01); fs=b(f*al[...,None])/np.maximum(b(al)[...,None],.01); A=[]
for c in range(3): A.append(np.polyfit(Db[...,c][body],fs[...,c][body],1))
print('painting -> picture',np.round(C,3).tolist()); print('drawing -> picture',np.round(A,3).tolist(),body.sum())
np.savez('/tmp/tile15.npz',P=P,al=al,D=D,A=A,C=C,f=f)
