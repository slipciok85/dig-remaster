"""pace50.py log ...: how fast everybody goes through the drawings in the recorded scenes, picture by picture: where he leaps"""
import sys,re,collections
P=re.compile(r'^CREW (\d+) id (\d+) pose (\S+) (\S+) n (\d+) of (\d+) roles (\d+) person (\d+) acts (\d+) take (-?\d+) kind (\d+) sight (\d+) number (\d+)(m?) .*? at (\S+) (\S+) scale')
C=re.compile(r'^COMES (\d+) room (\d+) actor (\d+) costume (\d+)')
for f in sys.argv[1:]:
    cost={}; last={}; R=[]; late=collections.Counter()
    for l in open(f,errors='replace'):
        m=C.match(l)
        if m: cost[int(m[3])]=int(m[4]); [last.pop(k) for k in list(last) if k[0]==int(m[3])]; continue
        if l.startswith('LATE'): late[cost.get(int(l.split()[3]))]+=1; continue
        m=P.match(l)
        if not m: continue
        t,i,n,person,take,num,mir,x,y=int(m[1]),int(m[2]),int(m[5]),int(m[8]),int(m[10]),int(m[13]),m[14],float(m[15]),float(m[16]); k=(i,person,n); o=last.get(k); last[k]=(t,take,num,mir,x,y)
        if not o or t-o[0]>200 or t<=o[0]: continue
        dt=(t-o[0])/1000.; far=((x-o[4])**2+(y-o[5])**2)**.5
        if take==o[1] and mir==o[3]:
            v=abs(num-o[2])/(dt*30)
            if v>=4 and abs(num-o[2])>=5: R.append((round(v,1),cost.get(i),person,t,take,o[2],num,round(far,1)))
        if far>7*max(1,dt*30): R.append((round(far,1),cost.get(i),person,t,'moves',o[1],take,round(far,1)))
    print(f,'late',dict(late.most_common(12)),'leaps',len(R)); best={}
    for r in R: best.setdefault((r[1],r[2],r[4]),[]).append(r)
    for k,L in sorted(best.items(),key=lambda q:-max(r[0] for r in q[1]))[:70]: print(k,len(L),sorted(L,reverse=True)[:3])
