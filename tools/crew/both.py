"""both.py out.jpg bin scene_anim[:from:to] ... : what the game shows and, under it, what we show at the same moments, on the same ground"""
import sys,os; sys.path[:0]=['/home/claude/work/crew','/home/claude/work/drawn','/home/claude/work/pup','/home/claude/work/beasts']
import crew,numpy as np,cv2,pickle
C=crew.CELLS; COLS=int(os.environ.get('COLS','15')); HIGH=int(os.environ.get('HIGH','128'))
def originals():
    f='/tmp/both.pkl'
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    os.chdir('/home/claude/work/drawn'); import ridge; from cos import palettes; from acts import load
    R=ridge.pictures('match/rm_all'); _,P=load(); PAL=palettes(20)[-1].astype(np.uint8); O={}
    for n,p in enumerate(P):
        q=R.get((p['costume'],p['key']))
        if q is None: continue
        x,y,px,on=q; O[n]=(x,y,np.dstack([PAL[px][...,:3],on.astype(np.uint8)*255]))
    pickle.dump(O,open(f,'wb')); return O
def plays():
    T={}; k=None
    for l in open(os.environ.get('PLAYS','/home/claude/work/crew/all.txt')):
        w=l.split()
        if w[0]=='S': k=w[1]; T[k]=[]
        elif w[0]=='P': T[k].append((float(w[1]),int(w[2])))
        elif w[0]=='E': T[k].append((float(w[1]),None))
    return T
def main(out,b,names):
    O=originals(); T=plays(); want={}
    for a in names: s,*r=a.split(':'); want.setdefault(s,[]).append((float(r[0]),float(r[1])) if r else None)
    G={}
    for nm,F in crew.scenes(b,set(want)): G[nm]=F
    rows=[]
    for s,W in want.items():
        F=G.get(s); L=T.get(s)
        if not F or not L: print('no',s); continue
        for w in W:
            a,z=w if w else (0,L[-1][0]); I=[i for i,(t,p) in enumerate(L[:-1]) if L[i+1][0]>a and t<z]
            if not I: continue
            n=COLS*max(1,min(4,int(np.ceil(len(I)/COLS*.75)))) if not w else COLS*max(1,int(np.ceil(len(I)/COLS)))
            if len(I)>n: I=[I[int(round(j))] for j in np.linspace(0,len(I)-1,n)]
            S=[]
            for i in I:
                t=(max(a,L[i][0])+min(z,L[i+1][0]))/2; fr=min(F,key=lambda q:abs(q[0]-t)); S.append((i,t,L[i][1],fr[1]))
            Z=[g for *_,B in S for g in B if g['z']]
            if not Z: print('nobody',s); continue
            x0=min(int(g['left']) for g in Z)-8; x1=max(int(g['left'])+g['w'] for g in Z)+8; y0=min(int(g['top']) for g in Z)-6; y1=max(int(g['top'])+g['h'] for g in Z)+8; w_,h_=x1-x0,y1-y0; cells=[]
            for i,t,p,B in S:
                f=np.full((h_,w_,3),(98,84,92),np.uint8); g=np.full((h_,w_,3),(98,84,92),np.float32); q=O.get(p)
                if q is not None:
                    x,y,px=q; e=cv2.resize(px,None,fx=C,fy=C,interpolation=cv2.INTER_NEAREST); X,Y=int((200+x)*C)-x0,int((100+y)*C)-y0; u0,v0=max(0,X),max(0,Y); u1,v1=min(w_,X+e.shape[1]),min(h_,Y+e.shape[0])
                    if u1>u0 and v1>v0: r=e[v0-Y:v1-Y,u0-X:u1-X]; m=r[...,3]>0; f[v0:v1,u0:u1][m]=r[...,2::-1][m]
                for o in B:
                    if o['z']: q_=crew.lay(o,x0,y0,w_,h_); al=q_[...,3:]/255; g=g*(1-al)+q_[...,2::-1]
                c=np.vstack([f,g.clip(0,255).astype(np.uint8)]); k=min(1.,HIGH/h_,1900/COLS/w_); c=cv2.resize(c,(max(1,int(w_*k)),max(1,int(2*h_*k))),interpolation=cv2.INTER_AREA); cv2.putText(c,'%d'%i,(2,9),0,.32,(0,255,255),1,cv2.LINE_AA); cells.append(np.pad(c,((0,0),(0,1),(0,0)),constant_values=60))
            for r in range(0,len(cells),COLS):
                R_=np.hstack(cells[r:r+COLS]); R_=np.pad(R_,((12,2),(0,0),(0,0))).copy(); cv2.putText(R_,s,(2,9),0,.36,(255,255,255),1,cv2.LINE_AA); rows.append(R_)
    if not rows: print('nothing'); return
    w=max(r.shape[1] for r in rows); im=np.vstack([np.pad(r,((0,0),(0,w-r.shape[1]),(0,0))) for r in rows]); cv2.imwrite(out,im,[1,90]); print(out,im.shape)
if __name__=='__main__': main(sys.argv[1],sys.argv[2],sys.argv[3:])
