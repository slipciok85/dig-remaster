"""python3 leaps.py bin [least]: where a drawing follows another that does not fit it: head, hands, hips or feet are suddenly somewhere else. In pixels of the drawings (he is 580 high)"""
import sys,os,pickle; sys.path[:0]=['/home/claude/work/crew','/home/claude/work/drawn','/home/claude/work/pup']
import crew,numpy as np
A='/home/claude/work/drawn/av1/'; at=pickle.load(open('/home/claude/work/drawn/match/at.pkl','rb')); name={v:k for k,v in at.items()}; C={}; P=[0,15,16,23,24,27,28]
def J(n):
    if n not in C: C[n]=np.load(A+n+'.npz')['J'][:,:33,:2]
    return C[n]
def points(b):
    n=name.get(b['take'],'')
    if not n or not os.path.exists(A+n+'.npz'): return None
    j=J(n); j=j[min(b['number'],len(j)-1)].astype(np.float64).copy(); k=max(.02,(b['y']-b['top'])/max(60.,-j[:,1].min()+60))
    if b['mirrored']: j[:,0]*=-1; j=j[[q if q==0 or q>32 else q for q in range(33)]]
    return j,k,n
if __name__=='__main__':
    least=float(sys.argv[2]) if len(sys.argv)>2 else 70; out=[]
    for nm,F in crew.scenes(sys.argv[1]):
        L={}
        for t,B in F:
            for i,b in enumerate(B):
                q=points(b); w=L.get((i,b['person'])); L[i,b['person']]=(t,b,q)
                if q is None or w is None or w[2] is None or t-w[0]>60 or (w[2][2]==q[2] and w[1]['mirrored']==b['mirrored'] and abs(w[1]['number']-b['number'])<9): continue
                d=q[0]-w[2][0]+np.array([b['x']-w[1]['x'],b['y']-w[1]['y']])/q[1]
                if q[2]!=w[2][2] or w[1]['mirrored']!=b['mirrored']: # left and right may have changed names
                    o=w[2][0]; best=[]
                    for a_,b_ in ((15,16),(23,24),(27,28)):
                        s=np.array([b['x']-w[1]['x'],b['y']-w[1]['y']])/q[1]; u=max(np.hypot(*(q[0][a_]-o[a_]+s)),np.hypot(*(q[0][b_]-o[b_]+s))); v=max(np.hypot(*(q[0][a_]-o[b_]+s)),np.hypot(*(q[0][b_]-o[a_]+s))); best.append(min(u,v))
                    e=max(best+[np.hypot(*d[0])])
                else: e=float(np.hypot(d[P,0],d[P,1]).max())
                if e>least: out.append((e,nm,'LBMlbm'[b['person']] if b['person']<6 else '?',t/1000,w[2][2].replace('act.',''),w[1]['number'],q[2].replace('act.',''),b['number']))
    out.sort(key=lambda q:-q[0]); print(len(out),'leaps in',len({q[1] for q in out}),'scenes')
    for q in out[:90]: print('%4.0f %-7s %s %5.2f s  %s %d > %s %d'%q)
