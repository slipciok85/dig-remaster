"""vs.py recdir out.jpg first last [pictures in a row]: every recorded scene in two rows, above what the game shows in 1995, below what was filmed, at the same moments"""
import sys,glob,pickle,os; O,out,a,b=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); N=int(sys.argv[5]) if len(sys.argv)>5 else 14
sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup','/home/claude/work/crew','/home/claude/work/beasts']; os.chdir('/home/claude/work/drawn')
import cv2,numpy as np,seq
from cos import palettes
R=__import__('ridge').pictures('match/rm_all'); REAL=seq.real(); rows=[]; H=int(os.environ.get("HIGH","150"))
ROOM={1015:15,1023:23}
_a=sys.argv; sys.argv=['x','/tmp/none']; sys.path.insert(0,'/home/claude/work/anim'); import record; sys.argv=_a; os.chdir('/home/claude/work/drawn'); PLACE={n:(j[3],j[4]) for n,j in enumerate(record.jobs(),1)}
for f in sorted(glob.glob(O+'/*.pkl')):
    q=pickle.load(open(f,'rb'))
    if not a<=q['no']<=b: continue
    c,an,room=q['c'],q['a'],ROOM.get(q['room'],q['room']); L=max((L for r,x,d,L in REAL.get(c,[]) if x==an),key=len,default=None)
    if not L: continue
    v=cv2.VideoCapture(f[:-4]+'.mp4'); T=[]
    while True:
        ok,p=v.read()
        if not ok: break
        T.append(p)
    if not T: continue
    t=[]; s=0.
    for k,n in L: t.append(s); s+=n/10.
    end=min(q['D'],len(T)/30.); I=np.linspace(0,max(.1,end-.05),N); h,w=T[0].shape[:2]; k=h/200.
    P=[]
    for x in I: P.append(L[max(0,int(np.searchsorted(t,x,side='right'))-1)][0])
    G=[(c,p) for p in P if (c,p) in R]
    if not G: continue
    X0=min(R[g][0] for g in G); X1=max(R[g][0]+R[g][2].shape[1] for g in G); Y0=min(R[g][1] for g in G); Y1=max(R[g][1]+R[g][2].shape[0] for g in G); X0-=6; X1+=6; Y0-=6; Y1+=6
    if X1-X0>150: m=(X0+X1)/2; X0,X1=m-75,m+75
    try: PAL=palettes(room)[0].astype(np.uint8)
    except Exception: PAL=palettes(15)[0].astype(np.uint8)
    # where the actor stood in the film: from the places that record.py knows
    import re
    ax,ay=q.get('at') or PLACE.get(q['no'],(None,None))
    e=H/(Y1-Y0); W=int((X1-X0)*e); A=[]; B=[]
    for x,p in zip(I,P):
        g=np.full((int(Y1-Y0),int(X1-X0),3),(92,84,98),np.uint8)
        if (c,p) in R:
            px_,py_,px,on=R[c,p]; u,v_=int(px_-X0),int(py_-Y0); r=PAL[px][...,:3][...,::-1]; u0,v0=max(0,-u),max(0,-v_); hh=min(px.shape[0],g.shape[0]-v_); ww=min(px.shape[1],g.shape[1]-u)
            if hh>v0 and ww>u0: z=g[v_+v0:v_+hh,u+u0:u+ww]; mm=on[v0:hh,u0:ww]; z[mm]=r[v0:hh,u0:ww][mm]
        A.append(cv2.resize(g,(W,H),interpolation=cv2.INTER_AREA if e<1 else cv2.INTER_NEAREST))
        i=min(len(T)-1,int(round(x*30))+4); F=T[i]
        if ax is None:
            P_,_=record.places(c,an); ax,ay=(q['x'][0]-min(p_[0] for p_ in P_),q['y'][0]-min(p_[1] for p_ in P_)) if P_ else (q['cam'][0],q['cam'][1]+36)
        x0=int(w/2+(ax+X0-q['cam'][0])*k); y0=int((ay+Y0-q['cam'][1]+100)*k); x1=x0+int((X1-X0)*k); y1=y0+int((Y1-Y0)*k); Z=np.zeros((y1-y0,x1-x0,3),np.uint8); a0,b0=max(0,-x0),max(0,-y0); s_=F[max(0,y0):y1,max(0,x0):x1]; Z[b0:b0+s_.shape[0],a0:a0+s_.shape[1]]=s_
        B.append(cv2.resize(Z,(W,H),interpolation=cv2.INTER_AREA))
    lab=np.zeros((14,W*N,3),np.uint8); cv2.putText(lab,'%d  %d_%d  room %d  %.1f s'%(q['no'],c,an,q['room'],q['D']),(3,11),0,.4,(0,255,255),1); rows+=[lab,np.hstack(A),np.hstack(B)]
w=max(r.shape[1] for r in rows); w=min(w,2400); rows=[r[:,:w] if r.shape[1]>=w else cv2.copyMakeBorder(r,0,0,0,w-r.shape[1],cv2.BORDER_CONSTANT) for r in rows]; s=np.vstack(rows); cv2.imwrite(out,s,[1,86]); print(out,s.shape)
