"flash.py recdir [no,no…]: pictures that are seen for one or two instants only, and sudden changes, in every film"
import sys,glob,pickle,cv2,numpy as np
O=sys.argv[1]; only=set(map(int,sys.argv[2].split(','))) if len(sys.argv)>2 else None
for g in sorted(glob.glob(O+'/*.pkl')):
    q=pickle.load(open(g,'rb'))
    if only and q['no'] not in only: continue
    v=cv2.VideoCapture(g[:-4]+'.mp4'); F=[]
    while True:
        ok,p=v.read()
        if not ok: break
        F.append(cv2.resize(cv2.cvtColor(p,cv2.COLOR_BGR2GRAY),(480,270),interpolation=cv2.INTER_AREA).astype(np.int16))
    if len(F)<5: print(q['no'],'short',len(F)); continue
    A=np.stack(F); d1=np.abs(A[1:]-A[:-1]); big=(d1>28).sum((1,2)); R=[]
    # one or two instants: there and back again
    for w in (1,2,3):
        a=np.abs(A[w+1:]-A[:-w-1]); mid=np.abs(A[1:-w]-A[:-w-1]); s=((mid>28)&(a<12)).sum((1,2)); med=np.median(s)
        
        for i in np.where(s>max(60,med*4+40))[0]:
            m=(mid[i]>28)&(a[i]<12); yy,xx=np.nonzero(m); R.append((int(i)+1,w,int(s[i]),'at %d-%d %d-%d'%(np.percentile(xx,5)*2,np.percentile(xx,95)*2,np.percentile(yy,5)*2,np.percentile(yy,95)*2)))
    med=np.median(big); S=[(int(i)+1,int(big[i])) for i in range(len(big)) if big[i]>max(250,6*np.median(big[max(0,i-8):i+9])+120)]
    if R or S: print(q['no'],'%d_%d'%(q['c'],q['a']),'flash',R[:10],'sudden',S[:10],flush=True)
