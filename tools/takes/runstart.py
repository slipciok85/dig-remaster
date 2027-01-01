"""from standing to running, as the films show it: python3 runstart.py make [person_side ...] -> out/<person>_<side>.npz goL: from standing until the first foot comes down in the run (goL_at: 0 the left one, .5 the right one)
python3 runstart.py look out.jpg person_side ..."""
import sys,os,time,numpy as np,cv2; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import mid as _m; _old=_m.between; _m.between=lambda J,threads=2,less=1:_old(J,threads,less)
from walks import *
from runs import RUN
from build import joints,jat
from redo import load
from instep import OFF
OUT='/home/claude/work/drawn/out/'; RATE=1.35
def one(p,s):
    t_=time.time(); n='%s_%s'%(p,s); f=OUT+n+'.npz'; z=dict(np.load(f)); b=[int(v) for v in z['box'][:2]]; H,W=z['idle_D'].shape[1:3]; b=(b[0],b[1],b[0]+W,b[1]+H); S,Js=z['idle_D'][0],z['idle_J'][0]; R,JR,_=load(n+'.run'); N=len(R)
    c=clip(RUN[s],p,s); B=(min(b[0],c.x0),min(b[1],c.y0),max(b[2],c.x0+c.D.shape[2]),max(b[3],c.y0+c.D.shape[1])); big=lambda q:put(q,b[0],b[1],B); less=lambda q:q[b[1]-B[1]:b[3]-B[1],b[0]-B[0]:b[2]-B[0]]
    SB=big(S); d=np.array([far(put(q,c.x0,c.y0,B),SB) for q in c.D]); top=np.percentile(d,60); E=beats(c); on=float(c.t[np.argmax(d>.14*top)]); E=[e for e in E if e[0]>on+6.5]
    j,foot=float(E[0][0]),E[0][1]; g=0. if foot=='L' else .5; per=float(np.mean(np.diff([e[0] for e in E[1:6]])))*2; rate=RATE
    if s=='behind': j+=OFF[p]/40*per; on=j-13.5 # see instep.py: where the foot comes down cannot be told from behind, the drawings of the run were moved by so much
    elif s=='front': on=j-9.5 # before that he squats
    elif s=='back': rate=1.6
    on=max(0.,on-(1. if s in ('side','slant','back') else 0.))
    k=int(round((j-on)/24/rate*60)); x=np.arange(k)/k; T=on+(j-on)*x; A=sample(c,T,3200,B); u=smooth(x/.16); A=[a if q>.97 else None for a,q in zip(A,u)] and A
    w_=.16 if s in ('side','slant','back') else .34; u=smooth(x/w_); m=int(np.sum(x<w_)); A[:m]=morph([SB]*m,A[:m],u[:m],3200); A[0]=SB
    back=((g-(1-x)*(j-on)/per)%1); v=smooth((x-.60)/.40); idx=np.round(back*N).astype(int)%N; A=morph(A,[big(R[i]) for i in idx],v,3200); A[0]=SB
    J=jat(joints(c),T); J=J-J[:1]+Js if np.abs(J[0]-Js).mean()<14 else J; J=J*(1-v[:,None,None])+JR[idx]*v[:,None,None]
    lost=[int((a[...,3]>40).sum()-(less(a)[...,3]>40).sum()) for a in A]
    z['goL_D']=np.stack([less(a) for a in A]); z['goL_J']=J.astype(np.float32); z['goL_at']=np.float32(g)
    for q in ('goR_D','goR_J','goR_deg','goL_deg','goR_at'): z.pop(q,None)
    np.savez_compressed(f+'.new.npz',**z); os.replace(f+'.new.npz',f); print('%s: from %.1f to %.1f (%s), %d drawings, two steps %.1f pictures, cut off %d, %d s'%(n,on,j,foot,k,per,max(lost),time.time()-t_),flush=True)
if __name__=='__main__' and sys.argv[1]=='make':
    for n in sys.argv[2:] or [p+'_'+s for p in ('low','brink','maggie') for s in ('side','slant','back','front','behind')]: one(*n.split('_'))
if __name__=='__main__' and sys.argv[1]=='look':
    from redo import view
    rows=[]; H=int(os.environ.get('H','170'))
    for n in sys.argv[3:]:
        z=np.load(OUT+n+'.npz'); R,_,_=load(n+'.run'); i0=int(round(float(z['goL_at'])*40)); D=np.concatenate([z['goL_D'],R[[(i0+q)%40 for q in (0,2,4,6)]]]); al=D[...,3].max(0)>60; ys,xs=np.nonzero(al); box=(max(0,ys.min()-4),ys.max()+5,max(0,xs.min()-4),xs.max()+5); C=[]
        for i,d in enumerate(D): g=view(d,box,H); cv2.putText(g,n if not i else '%d'%i if i<len(z['goL_D']) else 'run',(2,12),0,.4,(120,255,120),1); C.append(np.pad(g,((0,2),(0,2),(0,0))))
        rows.append(np.hstack(C))
    m=max(r.shape[1] for r in rows); q=np.vstack([np.pad(r,((0,0),(0,m-r.shape[1]),(0,0))) for r in rows]); cv2.imwrite(sys.argv[2],q,[1,88]); print(q.shape)
