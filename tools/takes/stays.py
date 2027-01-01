"""how long each step of a film takes in the scenes of the game: python3 stays.py -> how many drawings more that means
The game holds its pictures for a tenth of a second or longer, and often somebody moves slower than he was drawn. Then there have to be more drawings between two of them, or it looks as if he stopped at each one."""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np
_s=None
def stays():
    "clip -> {number: seconds from this drawing of the film to the next one, where it is slowest}"
    global _s
    if _s is not None: return _s
    import seq,small; from edits import FIX; from even import runs; from acttakes import SHORT; real=seq.real(); S={}
    for (c,p),F in FIX.items():
        G={i:f for i,f in F.items() if f and not f[0].split('_')[0] in ('idle','walk','run')}
        for a,R in runs(c,p,G,real,seq.played(c)):
            for clip,m,L in R:
                U=S.setdefault('%s_%s'%(SHORT[p],clip),{})
                for (t0,_,n0),(t1,_,n1) in zip(L,L[1:]):
                    if n0==n1 or t1-t0>30: continue
                    T=t1-t0; need=min(1.2,max(.1,abs(n1-n0)*.08)); T=T if T<=.26 or T<=need*1.3 else need
                    for n in range(min(n0,n1),max(n0,n1)): U[n]=max(U.get(n,0.),T/abs(n1-n0))
    # and what was measured in the scenes as they are played, see shown.py
    import os,pickle; f='/home/claude/work/drawn/match/shown.pkl'
    for c,U in (pickle.load(open(f,'rb')) if os.path.exists(f) else {}).items():
        for n,t in U.items(): V=S.setdefault(c,{}); V[n]=max(V.get(n,0.),t)
    _s=S; return S
if __name__=='__main__':
    S=stays(); more=0; w=[]
    for c,U in sorted(S.items()):
        q=sum(min(7,int(np.ceil(t*30))-1) for t in U.values()); more+=q; w.append((q,c,len(U),round(max(U.values() or [0]),2)))
    print(len(S),'clips, at most',more,'drawings between'); print(sorted(w,reverse=True)[:30])
