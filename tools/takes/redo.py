"""single drawings of the steps, runs, turns and of how they stand that the network has torn: python3 redo.py try out.jpg name.take a b [name.take a b ...]: every way to draw what lies between the drawings a and b (both good) anew
python3 redo.py put name.take a b way [...]: puts the chosen way in; afterwards python3 pack.py encode <name> <take>   ways: 1 1m 2 2m 4 4m (the network, sees them so much smaller, mirrored), snap (as before until half of the way, then as after it), bend (the good one beside it, bent)"""
import sys,os,numpy as np,cv2; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import mid,mend
OUT='/home/claude/work/drawn/out/'
def where(q):
    n,t=q.rsplit('.',1); f=OUT+'runs/%s.npz'%n if t=='run' and os.path.exists(OUT+'runs/%s.npz'%n) else OUT+n+'.npz'; return n,t,f,('D','J') if '/runs/' in f else (t+'_D',t+'_J')
def load(q):
    n,t,f,(d,j)=where(q); z=np.load(f); b=[int(v) for v in np.load(OUT+n+'.npz')['box']]; return z[d].copy(),z[j].copy(),b
WAYS=('1','1m','2','2m','4','4m','snap')
def between(D,J,b,a,c,way,loop):
    N=len(D); A,B=D[a%N],D[c%N]; Ja,Jb=J[a%N],J[c%N]; us=[(i-a)/(c-a) for i in range(a+1,c)]
    if way=='snap': return mend.snap(A,B,Ja,Jb,b,us)
    y0,y1,x0,x1=mend.tight(A,B); p,q=A[y0:y1,x0:x1],B[y0:y1,x0:x1]; m=way.endswith('m'); less=int(way[0])
    if m: p,q=p[:,::-1].copy(),q[:,::-1].copy()
    O=[]
    for r in mid.between([(p,q,u) for u in us],2,less): o=np.zeros_like(A); o[y0:y1,x0:x1]=r[:,::-1] if m else r; O.append(o)
    return O
def view(q,box,H):
    y0,y1,x0,x1=box; p0,p1=[float(v) for v in os.environ.get('PART','0:1').split(':')]; y0,y1=int(y0+(y1-y0)*p0),int(y0+(y1-y0)*p1); q=q[y0:y1,x0:x1]; a=q[...,3:]/255.; g=(q[...,:3]*a+np.array([98,84,92])*(1-a)).clip(0,255).astype(np.uint8)[...,::-1].copy(); return cv2.resize(g,None,fx=H/g.shape[0],fy=H/g.shape[0],interpolation=cv2.INTER_AREA)
if __name__=='__main__' and sys.argv[1]=='try':
    out=sys.argv[2]; L=sys.argv[3:]; rows=[]; H=int(os.environ.get('H','230'))
    for k in range(0,len(L),3):
        q,a,c=L[k],int(L[k+1]),int(L[k+2]); D,J,b=load(q); N=len(D); al=np.max([D[i%N][...,3] for i in range(a,c+1)],0)>60; ys,xs=np.nonzero(al); box=(max(0,ys.min()-4),ys.max()+5,max(0,xs.min()-4),xs.max()+5)
        r=[('was %d'%i,D[i%N]) for i in range(a,c+1)]
        for w in WAYS: r+=[('%s %d'%(w,i),p) for i,p in zip(range(a+1,c),between(D,J,b,a,c,w,1))]
        C=[]
        for t,p in r: g=view(p,box,H); cv2.putText(g,t,(2,12),0,.42,(0,255,255) if t[0]=='w' else (120,255,120),1); C.append(np.pad(g,((0,2),(0,2),(0,0))))
        per=max(1,2000//C[0].shape[1]); lab=np.zeros((14,2000,3),np.uint8); cv2.putText(lab,'%s %d-%d'%(q,a,c),(3,11),0,.42,(255,255,255),1); rows.append(lab)
        for i in range(0,len(C),per): z=np.hstack(C[i:i+per]); rows.append(np.pad(z,((0,0),(0,2000-z.shape[1]),(0,0))))
    s=np.vstack(rows); cv2.imwrite(out,s,[1,90]); print(s.shape)
if __name__=='__main__' and sys.argv[1]=='put':
    L=sys.argv[2:]
    for k in range(0,len(L),4):
        q,a,c,way=L[k],int(L[k+1]),int(L[k+2]),L[k+3]; n,t,f,(d,j)=where(q); z=dict(np.load(f)); D,J,b=load(q); N=len(D); P=between(D,J,b,a,c,way,1)
        for i,p in zip(range(a+1,c),P): z[d][i%N]=p
        np.savez_compressed(f+'.new.npz',**z); os.replace(f+'.new.npz',f); print(q,a,c,way,'is in',f)
if __name__=='__main__' and sys.argv[1]=='take':
    "python3 redo.py take name.take 5 other 42 6 other 43 ...: these drawings are those of another movement of the same person, seen from the same side"
    q=sys.argv[2]; n,t,f,(d,j)=where(q); z=dict(np.load(f)); L=sys.argv[3:]
    for i in range(0,len(L),3): D,J,_=load('%s.%s'%(n,L[i+1])); z[d][int(L[i])]=D[int(L[i+2])]; z[j][int(L[i])]=J[int(L[i+2])]
    np.savez_compressed(f+'.new.npz',**z); os.replace(f+'.new.npz',f); print(q,len(L)//3,'drawings taken over')
