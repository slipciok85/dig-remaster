"how often the pose that comes next is among the first six that are painted ahead: ahead.py poses.txt [ranked]"
import sys,struct,collections
from view import poses
from missing import read
P=poses(); byc=collections.defaultdict(list)
for n,p in enumerate(P): byc[p['c']].append(n)
def pairs(f='/home/claude/work/testdata/between.dat'):
    b=open(f,'rb').read(); na,n=struct.unpack_from('<ii',b,4); p=12; o={}
    for r in range(n):
        i,j,fl,dx,dy=struct.unpack_from('<3H2h',b,p); p+=10
        for t in range(fl>>1): p+=12+struct.unpack_from('<I',b,p+8)[0]
        o[i,j,fl&1]=(r,fl>>1)
    return o
B=pairs()
def way(A,C):
    "(steps, rank) as the game sees it"
    if A['rest'] or C['rest'] or not A['parts'] or len(A['parts'])!=len(C['parts']): return 0,0
    least=0; moved=False; rank=0
    for a,b in zip(A['parts'],C['parts']):
        if abs(a[1]-b[1])>24 or abs(a[2]-b[2])>24: return 0,0
        if a[0]==b[0] and bool(a[4])==bool(b[4]) and a[5]==b[5] and a[3]==b[3]: moved|=a[1]!=b[1] or a[2]!=b[2]; continue
        if a[5] or b[5] or abs(a[3]-b[3])>.02: return 0,0
        q=B.get((min(a[0],b[0]),max(a[0],b[0]),int(bool(a[4])!=bool(b[4]))))
        if not q: return 0,0
        least=min(least,q[1]) if least else q[1]; rank=max(rank,q[0]+1)
    return (least if least else 1 if moved else 0),rank
def nexts(n):
    A=P[n]; o=[]
    for m in byc[A['c']]:
        if m==n or P[m]['key']==A['key']: continue
        s,r=way(A,P[m])
        if s: o.append((r,m))
    return o
if __name__=='__main__':
    sig=collections.defaultdict(list)
    for n,p in enumerate(P): sig[p['c'],tuple((q[0],bool(q[4]),round(q[1],2),round(q[2],2)) for q in p['parts'])].append(n)
    ch={}; hit=tot=0; first=collections.Counter()
    for room,who,c,(ta,A),(tb,D),st,mov in read(sys.argv[1]):
        if not st: continue
        a=sig.get((c,tuple((q[0],q[1],q[2],q[3]) for q in A))); d=sig.get((c,tuple((q[0],q[1],q[2],q[3]) for q in D)))
        if not a or not d: continue
        if all(x[0]==y[0] and x[1]==y[1] for x,y in zip(A,D)): continue
        n=a[0]
        if n not in ch: ch[n]=nexts(n)
        L=ch[n]; tot+=1; hit+=any(m in d for r,m in L[:6]); 
        first[sum(1 for r,m in L if r==0)]+=1
        LR=sorted((r if r else 10**6,k,m) for k,(r,m) in enumerate(L)); first['ranked']+=any(m in d for r,k,m in LR[:6]); first['different pictures only']+=len({m for r,k,m in LR[:6]})>0
    print('changes with drawings',tot,'ready among the first six',hit,'ranked',first['ranked']); print('how many neighbours are only the same drawing elsewhere',sorted((k,v) for k,v in first.items() if isinstance(k,int))[:20]); print('neighbours',sorted(len(v) for v in ch.values())[::-1][:20])
