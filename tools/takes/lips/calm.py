"python3 calm.py out.png faces.pkl per state K : every film of talking in its calm stretch, as the engine draws it"
from strip import *
out,fp,per,st,K=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); D={f['id']:f for f in pickle.load(open(fp,'rb'))}; T=Takes(); L=[]; only=[int(v) for v in sys.argv[6:]]
for t in T.T:
    if t['person']<3 and t['kind'] in (1,15) and t['id'] in D and (not only or t['id'] in only):
        a,b=D[t['id']]['calm']
        if b-a<24: continue
        F=Film(T,t); I=[int(round(v))%t['n'] for v in np.linspace(a,b,per)]; L+=heads(T,t,F,D[t['id']],I,K,st,0,False,w=64,up=70,down=62)
I=sheet(L,per); cv2.imwrite(out,I[...,::-1]); print(I.shape)
