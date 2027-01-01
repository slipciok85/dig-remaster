"""how fast everybody has to be in the scenes: python3 tempo.py [least] -> for each animation of the game and each person the quickest stretches: times as fast as it was drawn, for how long, from which picture on
1 is the speed of the film; what is more than about 2.2 looks as if somebody pulled at him"""
import sys; sys.path[:0]=['/home/claude/work/drawn/engine','/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np
import seq,natural
from acts import load
from acttakes import OUT
def when(clip,_c={}):
    if clip not in _c: _c[clip]=np.asarray(natural.drawings(clip,np.load(OUT+clip+'.npz')['new'],10**6 and len(np.load('av1/act.%s.npz'%clip)['J'])),float)
    return _c[clip]
def tracks():
    "(scene, animation, person) -> [(second, picture, clip, moment)]"
    import acttable; T,clips=acttable.parts(); M={t['art']:t for t in T}; A,P=load(); by={(p['costume'],p['key']):p for p in P}; R=seq.real(); O={}
    for c in sorted(R):
        K={k:i for i,k in enumerate(seq.played(c))}
        for no,a,d,L in R[c]:
            t=0.; who={}; L=seq.slower(c,a,L) if hasattr(seq,'slower') else L
            for k,n in L:
                q=by.get((c,k))
                for part in (q['parts'] if q else ()):
                    m=M.get(part[0]); 
                    if m is not None and m['does']==4: m=M.get(m['base'])
                    if m is None or m['does']!=3: 
                        if m is not None: who.setdefault(m['person'],[]).append((t,K.get(k),None,0.))
                        continue
                    z=m['moments'][0]; who.setdefault(m['person'],[]).append((t,K.get(k),clips[z[0]],when(clips[z[0]])[z[1]]))
                t+=n/10
            for w,v in who.items(): O.setdefault((c,a,w),v)
    return O
def stretches(v,least=2.2,span=.25):
    r=[]; i=0
    while i<len(v)-1:
        if v[i][2] is None or v[i+1][2]!=v[i][2]: i+=1; continue
        j=i+1; s=np.sign(v[j][3]-v[i][3])
        while j+1<len(v) and v[j+1][2]==v[i][2] and np.sign(v[j+1][3]-v[j][3])==s and s!=0: j+=1
        d=abs(v[j][3]-v[i][3])/48; dt=v[j][0]-v[i][0]
        if d/max(dt,.1)>least and d>.25: r.append((round(d/max(dt,.1),1),round(dt,1),round(d,1),v[i][1],v[j][1],v[i][2]))
        i=j
    return r
if __name__=='__main__':
    least=float(sys.argv[1]) if len(sys.argv)>1 else 2.2
    for (c,a,w),v in tracks().items():
        r=stretches(v,least)
        if r: print('%d_%d'%(c,a),'LBM456'[w],'%.1fs'%(v[-1][0]),' '.join('%.1fx %.1fs(%s-%s %s)'%(x[0],x[1],x[3],x[4],x[5]) for x in r))
