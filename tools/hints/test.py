# Plays the story step by step and looks whether there is always the right hint.
import re
steps=[]
for l in open('hints.txt',encoding='utf8'):
    if l[0]=='@':
        a=[x.strip() for x in re.split(r'(?<!\|)\|(?!\|)',l[1:])]
        if not a[0].startswith('plus_'): steps.append(a)
from collections import defaultdict
st=defaultdict(int); own={}; flags=defaultdict(int); cls=defaultdict(int); var=defaultdict(int)
cls[(427,32)]=cls[(394,32)]=cls[(367,32)]=cls[(511,32)]=cls[(171,32)]=cls[(252,32)]=1; st[467]=1
def ev(e,neg=False):
    e=e.replace('&&',' and ').replace('||',' or ').replace('false','False'); e=re.sub(r'!(?!=)',' not ',e)
    return bool(eval(e,{'B':lambda n:flags[n],'S':lambda o:st[o],'C':lambda o,c:cls[(o,c)],'V':lambda n:var[n],'HAD':lambda o:o in own,'HAS':lambda o:own.get(o)==3,'T':lambda o:flags[('T',o)],'GONE':lambda o:o in own and own[o]!=3}))
def do(e):
    if '253, 28' in e: cls[(252,32)]=0; return
    e=re.split(r'\|\|',e)[0] if not e.startswith('(') else e
    for m in re.finditer(r'(!?)(\w+)\(([^()]*)\)(?:\s*(==|>=)\s*(\d+))?',e):
        n,f,a,_,v=m.groups(); a=[int(x) for x in a.split(',')]
        if f=='B': flags[a[0]]=0 if n else 1
        if f=='S': st[a[0]]=int(v)
        if f=='T': flags[('T',a[0])]=1
        if f=='V': var[a[0]]=int(v)
        if f=='C': cls[tuple(a)]=0 if n else 1
        if f=='HAD': own.setdefault(a[0],3)
        if f=='GONE': own[a[0]]=254
bad=0
extra={'mubridge':lambda:(cls.__setitem__((253,28),1),cls.__setitem__((252,32),1)),'hole':lambda:(flags.__setitem__(59,1),var.__setitem__(315,9),own.setdefault(192,3)),'trap':lambda:None,'chasm':lambda:flags.__setitem__(84,1),'dome':lambda:None,'cave':lambda:own.setdefault(439,3),'pyramid':lambda:var.__setitem__(315,12),'pass':lambda:None,'monster':lambda:var.__setitem__(315,13)}
for k,(name,rooms,op,done) in enumerate(steps):
    open_=[s[0] for s in steps if ev(s[2]) and not ev(s[3])]
    ok=name in open_
    first=open_[0] if open_ else None
    print(('' if ok else '!!! ')+name,'| list:',' '.join(open_[:7]))
    bad+=not ok
    if ev(done): print('   already done'); 
    do(done); extra.get(name,lambda:None)()
    if not ev(done) and done!='false': print('   !!! not done after doing'); bad+=1
print('problems',bad)
