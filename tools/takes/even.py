"""holds in the middle of a movement: python3 even.py -> every scene in which somebody stops for a moment and then goes on in the same direction
The game shows ten pictures in a second at best and holds many of them; the films were drawn as one movement. See EVEN in small.py"""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np
def runs(c,p,F,real,K):
    "-> [(clip, mirrored, [(t, picture, number)])] for each time that this scene is played"
    ix={k:i for i,k in enumerate(K)}
    for r,a,d,L in real.get(c,[]):
        t=0.; R=[]
        for k,n in L:
            i=ix.get(k); f=F.get(i) if i is not None else None
            if f is None: R.append(None)
            else:
                if R and R[-1] and R[-1][0]==f[0] and R[-1][1]==f[2]: R[-1][2].append((t,i,f[1]))
                else: R.append((f[0],f[2],[(t,i,f[1])]))
            t+=n/10.
            if t>40: break
        yield a,[r for r in R if r]
def pieces(L):
    "parts in which the numbers only go up or only go down"
    o=[]; s=0; d=0
    for i in range(1,len(L)):
        e=np.sign(L[i][2]-L[i-1][2])
        if e and d and e!=d: o.append((s,i-1,d)); s=i-1; d=e # the last one before he turns round belongs to both
        elif e: d=e
    if d: o.append((s,len(L)-1,d))
    return o
if __name__=='__main__':
    import seq,small; from edits import FIX; real=seq.real(); seen=set()
    for (c,p),F in sorted(FIX.items(),key=str):
        for a,R in runs(c,p,F,real,seq.played(c)):
            for clip,m,L in R:
                if clip.split('_')[0] in ('idle','walk'): continue
                for s,e,d in pieces(L):
                    q=L[s:e+1]; H=[]
                    for i in range(1,len(q)-1): # a hold with movement before and after it
                        T=q[i+1][0]-q[i][0]
                        if .24<T<1.2 and abs(q[i][2]-q[0][2])>1 and abs(q[-1][2]-q[i+1][2])>1: H.append((round(q[i][0],1),round(T,1),'p%d'%q[i][1],'#%d>%d'%(q[i][2],q[i+1][2])))
                    k=(c,p,clip,tuple(H))
                    if H and k not in seen: seen.add(k); print(c,p,'anim',a,clip,'m' if m else '','t %.1f-%.1f pictures %d-%d numbers %d-%d (%.0f in a second)'%(q[0][0],q[-1][0],q[0][1],q[-1][1],q[0][2],q[-1][2],abs(q[-1][2]-q[0][2])/max(.1,q[-1][0]-q[0][0])),'holds',H[:6])
