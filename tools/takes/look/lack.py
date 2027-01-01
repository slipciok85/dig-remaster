"lack.py: the films that do not hold all of the drawings that are needed"
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import os; os.chdir('/home/claude/work/drawn')
import acttakes,numpy as np
L=[]
for p in acttakes.SHORT:
    for c,N in acttakes.used(p).items():
        f='t/act/%s.npz'%c; z=np.load(f)['new'] if os.path.exists(f) else None; src='out/act_%s.npz'%c
        if not os.path.exists(src): print('no such film',c,sorted(N)[:5],file=sys.stderr); continue
        if z is None or os.path.getmtime(f)<os.path.getmtime(src) or any(k>=len(z) or z[k]<0 for k in N): L.append(c)
print(' '.join(L))
