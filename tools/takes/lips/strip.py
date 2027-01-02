"""python3 strip.py out.png K cols faces.pkl take:step[:first:last] ... [-s state] [-l lids] [-o only the result] : heads of films with where the eyes and the mouth are thought to be (left), and as the engine draws them (right)"""
from follow import *
from eyes import BOX
import lips
def heads(T,t,F,f,idx,K=2,mouth=None,lids=0,both=True,w=78,up=72,down=78):
    "mouth None: he says nothing"
    out=[]; p=t['person']
    for j in idx:
        c,x,y=F.q[j]; hx,hy=F.h[j]-(x,y); pad=cv2.copyMakeBorder(c,120,120,120,120,cv2.BORDER_CONSTANT,value=(0,0,0,0)); x0=int(round(hx))+120-w; y0=int(round(hy))+120-up; q=pad[max(0,y0):y0+up+down,max(0,x0):x0+2*w].copy(); q=cv2.copyMakeBorder(q,0,up+down-q.shape[0],0,2*w-q.shape[1],cv2.BORDER_CONSTANT,value=(0,0,0,0)); ox,oy=x+x0-120,y+y0-120
        big=lambda d:cv2.resize(on(d.astype(np.float32),(96,104,116)),None,fx=K,fy=K,interpolation=cv2.INTER_CUBIC if K>1 else cv2.INTER_AREA)
        sh=f['share'][j]; qu=f['quiet'][j]; m=[f['m'][j,b] if f['m'][j,b].any() else None for b in range(3)]; ms=255 if mouth is not None else qu
        if ms==0: m[0]=None
        B=big(lips.paint(q[...,:3].copy(),q[...,3].copy(),ox,oy,p,f['sight'][j],m,mouth or 0,gone=f['gone'][j],lids=max(lids,int(f['lids'][j])),share=(ms/255,sh[1]/255,sh[2]/255),more=[f['more'][j][k]/255 for k in (0,1)] if 'more' in f else (0,0)))
        r=[B]
        if both:
            a=q[...,3:].astype(np.float32)/255; A=big(np.dstack([q[...,:3]*a,q[...,3]]))
            for b in range(3):
                if not sh[b]: continue
                I=np.linalg.inv(A3(f['m'][j,b])); v=int(f['sight'][j,b]); col=[(0,255,255),(255,255,0),(255,120,255)][v]
                if b==0: z=line_of(p,v)
                else: bx=sorted(BOX[PEOPLE[p],SIGHT[v]],key=lambda q:q[0]); bx=[None]*(2-len(bx))+bx; q_=bx[b-1]; z=np.array([(q_[0],q_[1]),(q_[2],q_[1]),(q_[2],q_[3]),(q_[0],q_[3]),(q_[0],q_[1])],float)
                u=(I@np.c_[z,np.ones(len(z))].T)[:2].T-(ox,oy); cv2.polylines(A,[np.round((u+.5)*K*8).astype(int)],False,col,1,cv2.LINE_AA,3)
            s=f.get('score'); cv2.putText(A,' '.join('%d'%(100*z) for z in s[j])+(' q%d'%(100*f['silent'][j]) if 'silent' in f else ''),(3,A.shape[0]-5),0,.36 if K>1 else .3,(255,255,255),1,cv2.LINE_AA); r=[A,B]
        r=np.hstack(r); cv2.putText(r,'%d'%j,(3,13),0,.42,(255,255,255),1,cv2.LINE_AA)
        if f['lids'][j]: cv2.putText(r,'shut',(3,27),0,.4,(255,255,0),1,cv2.LINE_AA)
        out.append(r)
    return out
def sheet(L,cols):
    L=list(L)
    while len(L)%cols: L.append(np.zeros_like(L[0]))
    return np.vstack([np.hstack(L[i:i+cols]) for i in range(0,len(L),cols)])
if __name__=='__main__':
    a=sys.argv[1:]; opt={}
    for k in ('-s','-l'):
        if k in a: i=a.index(k); opt[k]=int(a[i+1]); del a[i:i+2]
    both='-o' not in a; a=[q for q in a if q!='-o']; out,K,cols,fp=a[0],float(a[1]),int(a[2]),a[3]; K=int(K) if K==int(K) else K; D={f['id']:f for f in pickle.load(open(fp,'rb'))}; T=Takes(); L=[]
    for z in a[4:]:
        z=[int(q) for q in z.split(':')]; t=T.T[z[0]]; F=Film(T,t); L+=heads(T,t,F,D[z[0]],range(z[2] if len(z)>2 else 0,min(t['n'],z[3]) if len(z)>3 else t['n'],z[1]),K,opt.get('-s'),opt.get('-l',0),both)
    I=sheet(L,cols); cv2.imwrite(out,I[...,::-1]); print(I.shape,len(L))
