"""how somebody comes to stand, without torn feet: python3 stops.py look out.jpg            which drawing of each walk is nearest to standing, for each foot
python3 stops.py make [name ...]      -> out/<name>.npz stopL, stopR anew; afterwards pack.encode(name, only=['stopL','stopR'])
Before: each drawing of the walk was mixed with the standing one, however far they were from each other. Now he goes on until his feet are nearly where they will stand, and only that little way is drawn between"""
import sys,os,numpy as np,cv2; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import mid,mend
OUT='/home/claude/work/drawn/out/'; NAMES=['%s_%s'%(p,s) for p in ('low','brink','maggie') for s in ('front','slant','side','back','behind')]
def small(q,k=.25): a=q[...,3:]/255.; return cv2.resize(np.dstack([q[...,:3]*a,q[...,3]]).astype(np.float32),None,fx=k,fy=k,interpolation=cv2.INTER_AREA)
def low(q): h=q.shape[0]; return q[int(h*.45):]
def nearest(L,S,h,lo=.10,hi=.46):
    "the number in the cycle, after the foot that comes down at phase h, where he is most like standing; his legs count"
    n=len(L); s=small(S); ys=np.nonzero(S[...,3].max(1)>60)[0]; y0=int((ys[0]+(ys[-1]-ys[0])*.5)*.25); best=None; R=[]
    for i in range(int(round((h+lo)*n)),int(round((h+hi)*n))+1):
        q=small(L[i%n]); d=np.abs(q-s); v=float(d[y0:].mean()*2+d[:y0].mean()); R.append((v,i)); 
    return min(R),R
if __name__=='__main__' and sys.argv[1]=='look':
    rows=[]
    for name in NAMES:
        z=np.load(OUT+name+'.npz'); L=z['walk_D']; S=z['idle_D'][0]; C=[]
        for h in (0.,.5):
            (v,i),R=nearest(L,S,h); al=np.max([S[...,3],L[i%60][...,3]],0)>60; ys,xs=np.nonzero(al); box=slice(ys.min()-2,ys.max()+3),slice(max(0,xs.min()-2),xs.max()+3)
            for t,q in (('%s %d'%('LR'[h>0],i),L[i%60]),('stand %.1f'%v,S)):
                q=q[box]; a=q[...,3:]/255.; g=(q[...,:3]*a+np.array([98,84,92])*(1-a)).astype(np.uint8)[...,::-1].copy(); g=cv2.resize(g,None,fx=230/g.shape[0],fy=230/g.shape[0],interpolation=cv2.INTER_AREA); cv2.putText(g,t,(2,12),0,.4,(0,255,255),1); C.append(np.pad(g,((0,2),(0,2),(0,0))))
        r=np.hstack(C); cv2.putText(r,name,(2,226),0,.4,(255,255,255),1); rows.append(r)
    W=[]
    for i in range(0,len(rows),5): r=np.hstack(rows[i:i+5]); W.append(r)
    w=max(r.shape[1] for r in W); s=np.vstack([np.pad(r,((0,0),(0,w-r.shape[1]),(0,0))) for r in W]); cv2.imwrite(sys.argv[2],s,[1,88]); print(s.shape)
def cut(q,box,t,H=200,c=(0,255,255)):
    q=q[box]; a=q[...,3:]/255.; g=(q[...,:3]*a+np.array([98,84,92])*(1-a)).astype(np.uint8)[...,::-1].copy(); g=cv2.resize(g,None,fx=H/g.shape[0],fy=H/g.shape[0],interpolation=cv2.INTER_AREA); cv2.putText(g,t,(2,12),0,.4,c,1); return np.pad(g,((0,2),(0,2),(0,0)))
def field(*Q): al=np.max([q[...,3] for q in Q],0)>60; ys,xs=np.nonzero(al); return slice(max(0,ys.min()-2),ys.max()+3),slice(max(0,xs.min()-2),xs.max()+3)
if __name__=='__main__' and sys.argv[1]=='ways':
    "python3 stops.py ways out.jpg name ...: the middle between the nearest drawing and standing, drawn in every way"
    import redo; rows=[]
    for name in sys.argv[3:]:
        name,_,at=name.partition(':'); z=np.load(OUT+name+'.npz'); L=z['walk_D']; S=z['idle_D'][0]; JL=z['walk_J']; Js=z['idle_J'][0]; b=[int(v) for v in z['box']]
        for h in (0.,.5):
            i=nearest(L,S,h)[0][1]
            if at: i=int(at.split(',')[h>0])
            D=np.stack([L[i%60],S,S]); J=np.stack([JL[i%60],Js,Js]); D=np.stack([L[i%60],np.zeros_like(S),S]); J=np.stack([JL[i%60],Js,Js]); box=field(L[i%60],S); C=[cut(L[i%60],box,'%s %s %d'%(name,'LR'[h>0],i))]
            for w in redo.WAYS: C.append(cut(redo.between(D,J,b,0,2,w,0)[0],box,w,c=(120,255,120)))
            C.append(cut(S,box,'stand')); rows.append(np.hstack(C))
    per=2; R=[]; w=max(r.shape[1] for r in rows)
    rows=[np.pad(r,((0,0),(0,w-r.shape[1]),(0,0))) for r in rows]
    s=np.vstack(rows); cv2.imwrite(sys.argv[2],s,[1,88]); print(s.shape)
# from which drawing of the walk he goes over to standing, and which way of drawing what lies between is whole: chosen by eye, see 'ways'
HOW=dict(low_front=((9,'2'),(36,'2')),low_slant=((18,'2'),(36,'2')),low_side=((9,'2m'),(49,'1')),low_back=((20,'2'),(37,'2')),low_behind=((15,'2'),(45,'2')),
 brink_front=((6,'2'),(36,'2')),brink_slant=((18,'1'),(38,'2')),brink_side=((14,'1m'),(42,'4')),brink_back=((19,'2'),(39,'1m')),brink_behind=((21,'2'),(47,'4')),
 maggie_front=((11,'2'),(36,'2')),maggie_slant=((18,'1'),(40,'1')),maggie_side=((15,'1'),(39,'2m')),maggie_back=((24,'1'),(36,'1')),maggie_behind=((17,'2'),(49,'2')))
N=25; LEAVES=.34
def plan(d):
    "-> for each of the drawings: how far he is in his walk (parts of a cycle after the foot came down), or how far from there to standing"
    P=[]; u1=d/.36 if d<=.36*LEAVES else LEAVES+(d-.36*LEAVES)/(.36*1.9); end=.93
    for k in range(N):
        u=k/N
        if u<=u1: P.append(('walk',.36*u if u<=LEAVES or d<=.36*LEAVES else .36*LEAVES+(u-LEAVES)*.36*1.9))
        else: x=min(1.,(u-u1)/max(.12,end-u1)); s0=1.25; P.append(('to',x*(s0+x*(3-2*s0)+x*x*(s0-2))))
    return P
def stop(name,k,z=None):
    import redo
    z=np.load(OUT+name+'.npz') if z is None else z; L,S,JL,Js=z['walk_D'],z['idle_D'][0],z['walk_J'],z['idle_J'][0]; b=[int(v) for v in z['box']]; h=k*.5; i,way=HOW[name][k]; A=L[i%60]; Ja=JL[i%60]; P=plan(i/60-h); D=[None]*N; J=[None]*N; O=np.zeros_like(S)
    M=redo.between(np.stack([A,O,S]),np.stack([Ja,Js,Js]),b,0,2,way,0)[0]; Jm=(Ja+Js)/2; lo=[];hi=[]
    for n,(what,v) in enumerate(P):
        if what=='walk': q=(h+v)*60; D[n]=L[int(round(q))%60]; J[n]=JL[int(round(q))%60]
        else:
            J[n]=Ja*(1-v)+Js*v
            if v<.03: D[n]=A
            elif v>.985: D[n]=S
            elif abs(v-.5)<.02: D[n]=M
            elif v<.5: lo.append((n,v*2))
            else: hi.append((n,v*2-1))
    for L_,p,q in ((lo,A,M),(hi,M,S)):
        if not L_: continue
        y0,y1,x0,x1=mend.tight(p,q)
        for (n,_),r in zip(L_,mid.between([(p[y0:y1,x0:x1],q[y0:y1,x0:x1],float(u)) for _,u in L_],2,1)): o=np.zeros_like(S); o[y0:y1,x0:x1]=r; D[n]=o
    return np.stack(D),np.stack(J)
if __name__=='__main__' and sys.argv[1]=='make':
    for name in sys.argv[2:] or NAMES:
        z=dict(np.load(OUT+name+'.npz'))
        for k,t in ((0,'stopL'),(1,'stopR')): D,J=stop(name,k,z); assert D.shape==z[t+'_D'].shape and J.shape==z[t+'_J'].shape,(D.shape,z[t+'_D'].shape,J.shape,z[t+'_J'].shape); z[t+'_D']=D; z[t+'_J']=J.astype(z[t+'_J'].dtype)
        np.savez_compressed(OUT+name+'.new.npz',**z); os.replace(OUT+name+'.new.npz',OUT+name+'.npz'); print(name,flush=True)
