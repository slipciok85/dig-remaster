"which things of a place appear or go while somebody does something: script, costume, animation, object and its state"
import re,glob,os,sys
D='/home/claude/work/scr/'; acts={int(l.split()[1].split('_')[0]) for l in open('/home/claude/work/crew/all.txt') if l[0]=='S'}
usual={14,15,16,17,18,12,13,19,40}
out=[]
for f in sorted(glob.glob(D+'*.txt')):
    L=open(f,errors='replace').read().split('\n'); ev=[]
    for n,l in enumerate(L):
        m=re.search(r'setCostume\((\d+)\)',l)
        if m: ev.append((n,'C',int(m.group(1))))
        m=re.search(r'animateActor\((\d+),(\d+)\)',l)
        if m: ev.append((n,'A',(int(m.group(1)),int(m.group(2)))))
        m=re.search(r'(drawObject|setState|setObjectState|drawObjectAt|drawBox)\(([^)]*)\)',l)
        if m: ev.append((n,'O',m.group(1)+'('+m.group(2)+')'))
    cs=[(n,v) for n,k,v in ev if k=='C' and v in acts and v not in usual]
    if not cs or not any(k=='O' for _,k,_ in ev): continue
    # from the first costume of an action on, with what changes within 60 lines of it
    near=[e for e in ev if any(-45<=e[0]-n<=75 for n,_ in cs)]
    if any(k=='O' for _,k,_ in near): out.append((os.path.basename(f),near))
for f,near in out:
    print('==',f); print('  '+'  '.join('%d:%s%s'%(n,{'C':'costume ','A':'anim ','O':''}[k],v if k!='A' else '%d,%d'%v) for n,k,v in near))
print(len(out))
