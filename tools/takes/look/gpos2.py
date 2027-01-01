"""gpos2.py scene anim [a-b]: where everybody stands in every picture of a scene, and which drawing it is (numbers of the films), from the last table"""
import sys; av=sys.argv[1:]; sys.argv=['x']; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import os; os.chdir('/home/claude/work/drawn')
import seq,pickle; from acts import load
T=pickle.load(open('match/seq/table.pkl','rb')); M={t['art']:t for t in T}; A,P=load(os.environ['SUITS']) if 'SUITS' in os.environ else load(); K={(p['costume'],p['key']):p for p in P}; REAL=seq.real(); s=int(av[0]); a0,a1=(int(v) for v in av[2].split('-')) if len(av)>2 else (0,999)
for row,an,dr,S in REAL[s]:
    if str(an)!=av[1]: continue
    t=0
    for i,(k,n) in enumerate(S):
        p=K.get((s,k)); o=[]
        for (a,ax,ay,sc,fl,cut) in (p['parts'] if p else ()):
            q=M.get(a)
            if q is None: o.append('old%d'%a); continue
            e=sc/p['fine']; x,y=q['at']; w=q['w']; o.append('%s %s%s (%.1f,%.1f)%s'%(q['person'][0].upper(),('%s#%d'%(q['clip'],q['number'])) if q['clip'] else 'S%s'%q['sight'],'m' if bool(q['mirrored'])!=bool(fl) else '',ax+e*(w-x if fl else x),ay+e*y,' x%.2f'%sc if abs(sc-1)>.02 else ''))
        if a0<=i<=a1: print('  %3d %.1f*%d '%(i,t/10,n)+' | '.join(o))
        t+=n
    break
