"""which scenes need more time: python3 gentler.py [speed] -> for each animation the pictures during which somebody has to be faster than "speed" times what was drawn, and how many times as long they would have to stay
Being late by a third of a second is allowed; where the game holds a picture for two seconds everybody has the time to get there"""
import sys; sys.path[:0]=['/home/claude/work/drawn/engine','/home/claude/work/drawn','/home/claude/work/pup']
import os,numpy as np
if sys.argv[1:2]==['write'] and os.path.exists('/home/claude/work/drawn/match/gentler.json'): os.rename('/home/claude/work/drawn/match/gentler.json','/home/claude/work/drawn/match/gentler.old.json') # only what was written by hand counts
import seq,tempo,natural
HAND=dict(seq.SLOWER)
from acttakes import OUT
def ends(clip): w=tempo.when(clip); return float(w[-1])
def closed(clip): return int(float(np.load('av1/act.%s.npz'%clip)['at'])+.5)&1
def need(p,q):
    "natural seconds from one moment to the next"
    if p[2] is None or q[2] is None: return .25 if p[2]!=q[2] else 0.
    if p[2]==q[2]:
        d=abs(q[3]-p[3])
        if closed(p[2]) and d>ends(p[2])/2: d=min(d,ends(p[2])-d+12)
        return d/48.
    a=min(p[3],ends(p[2])-p[3]) if closed(p[2]) else 14; b=min(q[3],ends(q[2])-q[3]) if closed(q[2]) else 14; return min(.45,(a+b)/48.)+.2
def scene(v,V=1.8,late=.33,most=60):
    "v: what one person does, see tempo.tracks() -> [(first picture, last picture, factor)]"
    r=[]; lag=0.; i=0; v=v[:most]; run=None
    for p,q in zip(v[:-1],v[1:]):
        dt=q[0]-p[0]; d=need(p,q)
        if dt>=2: lag=0.; run=None; continue
        if run is None: run=[p[1],q[1],0.,0.,[]]
        run[2]+=d/V; run[3]+=dt; run[4]+=[p[1],q[1]]; lag=max(0.,lag+d/V-dt)
        if lag==0: run=None
        elif lag>late: r.append((lag,min(run[4]),max(run[4]),(run[2]-late*.8)/run[3]))
    return r
if __name__=='__main__' and not (len(sys.argv)>1 and sys.argv[1]=='write'):
    V=float(sys.argv[1]) if len(sys.argv)>1 else 1.8; T={}
    for (c,a,w),v in tempo.tracks().items():
        for lag,x,y,f in scene(v,V): T.setdefault((c,a),[]).append((round(f,2),x,y,'LBM456'[w],round(lag,2)))
    for k in sorted(T):
        L=T[k]; best=max(L); x,y=min(q[1] for q in L if q[1] is not None),max(q[2] for q in L if q[2] is not None); print('%d_%d'%k,'*' if k in seq.SLOWER else ' ','pictures %d-%d'%(x,y),'x%.2f'%best[0],'late %.1f s'%max(q[4] for q in L),''.join(sorted({q[3] for q in L})),'worst at %d-%d'%best[1:3])
# python3 gentler.py write [speed]: how many times as long each picture would have to stay so that nobody is late by more than a third of a second -> match/gentler.json, read by seq.py besides SLOWER
def runs(v,V,late):
    "-> the pictures that lie in stretches where somebody comes too late, and how much longer they have to be"
    r=[]; lag=0.; run=[]; d_=t_=0.; worst=0.
    def done():
        if worst>late: r.append((run[:],max(1.05,(d_-late*.75)/max(t_,.05))))
    for p,q in zip(v[:-1],v[1:]):
        dt=q[0]-p[0]
        if dt>=2: done(); run=[]; d_=t_=lag=worst=0.; continue
        d=need(p,q); new=max(0.,lag+d/V-dt)
        if new==0 or not run and new<=0: done(); run=[]; d_=t_=lag=worst=0.; continue
        run+=[p[1]]+([q[1]] if False else []); d_+=d/V; t_+=dt; lag=new; worst=max(worst,lag)
    done(); return r
def write(V=1.8,late=.33,cap=2.6):
    import json; hand=dict(HAND); seq.SLOWER.clear(); seq.SLOW.clear(); seq._real=None; T=tempo.tracks(); seq.SLOWER.update(hand); by={}
    for (c,a,w),v in T.items(): by.setdefault((c,a),[]).append(v[:80])
    out={}
    for (c,a),L in sorted(by.items()):
        if any(len(e)>3 for e in hand.get((c,a),())) or c==1: continue
        F={}
        for x,y,f in hand.get((c,a),()): F.update({k:f for k in range(x,y+1)})
        first=dict(F)
        for _ in range(12):
            changed=False
            for v in L:
                t=0.; u=[]
                for p,q in zip(v,v[1:]+[None]):
                    u.append((t,)+tuple(p[1:])); dt=(q[0]-p[0]) if q else .1; t+=dt*(F.get(p[1],1.) if dt<2 else 1.)
                for pics,f in runs(u,V,late):
                    for k in set(pics):
                        g=min(cap,F.get(k,1.)*min(f,1.25))
                        if g>F.get(k,1.)+.02: F[k]=g; changed=True
            if not changed: break
        F={k:round(f*10)/10 for k,f in F.items() if k is not None and round(f*10)/10>=1.1}
        if F=={k:round(f*10)/10 for k,f in first.items()}: continue
        R=[]
        for k in sorted(F):
            if R and R[-1][1]==k-1 and abs(R[-1][2]-F[k])<.05: R[-1][1]=k
            else: R.append([k,k,F[k]])
        out['%d_%d'%(c,a)]=R; print('%d_%d'%(c,a),'*' if (c,a) in hand else ' ',' '.join('%d-%d x%.1f'%tuple(r) for r in R))
    json.dump(out,open('match/gentler.json','w')); print(len(out),'scenes')
if __name__=='__main__' and len(sys.argv)>1 and sys.argv[1]=='write': write(*[float(q) for q in sys.argv[2:]])
