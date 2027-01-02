# takes.dat with the new films: the same tables, other drawings. python3 join60.py OUT
import sys,pickle,struct,os,glob,re
sys.path.insert(0,'/home/claude/dig-page/tools/takes/lips')
import numpy as np
from takes import *
IN='/dev/shm/t/takes_23.dat'; OUT=sys.argv[1]; W_='/home/claude/work/suitpack/'; T=Takes(IN); NEW={}
for f in glob.glob(W_+'blocks_*.pkl'):
    i=int(re.findall(r'\d+',os.path.basename(f))[0]); b=pickle.load(open(f,'rb')); NEW[i]=[x for g in b for x in g]; assert len(NEW[i])==T.T[i]['n'],(i,len(NEW[i]),T.T[i]['n'])
d=pickle.load(open(W_+'dozens_410.pkl','rb')); t=T.T[410]; L=[]
T.f.seek(0); raw=open(IN,'rb')
def old(t,j): raw.seek(int(t['off'][j])); return raw.read(int(t['off'][j+1]-t['off'][j]))
L=[old(t,j) for j in range(t['n'])]
for s_,g in d.items(): L[s_*12:s_*12+len(g)]=g
NEW[410]=L; print('new films',sorted(NEW))
# the head of the file up to the drawings, with new offsets
raw.seek(0); head=bytearray(raw.read(T.tables_end)); first=min(int(t['off'][0]) for t in T.T); print('tables end',T.tables_end,'first drawing',first)
# where each table of offsets lies
p=T.head_end; at=[]
for t in T.T:
    p+=struct.calcsize('<4B3H2hf')+t['n']*62
    if t['face'] is not None: p+=t['n']*28
    at.append(p); p+=(t['n']+1)*4
assert p==T.tables_end; order=sorted(range(len(T.T)),key=lambda i:int(T.T[i]['off'][0])); raw.seek(T.tables_end); gap=raw.read(first-T.tables_end); pos=first
with open(OUT,'wb') as o:
    o.write(head); o.write(gap); end=first
    for i in order:
        t=T.T[i]; a,b=int(t['off'][0]),int(t['off'][-1]); assert a==end,(i,a,end); end=b; off=[pos]
        if i in NEW:
            for x in NEW[i]: o.write(x); off.append(off[-1]+len(x))
        else:
            raw.seek(a); n=b-a
            while n: x=raw.read(min(n,1<<22)); o.write(x); n-=len(x)
            off=[int(v)-a+pos for v in t['off']]
        pos=off[-1]; head[at[i]:at[i]+4*len(off)]=np.array(off,'<u4').tobytes()
    raw.seek(end); tail=raw.read(); o.write(tail); print('after the drawings',len(tail)); o.seek(0); o.write(head)
print(os.path.getsize(IN),os.path.getsize(OUT))
