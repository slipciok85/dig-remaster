import sys; sys.path[:0]=['/home/claude/work/crew','/home/claude/work/drawn','/home/claude/work/pup']
import crew,pickle
# flow.py bin scene [scene ...]: which drawings are shown, in short
at=pickle.load(open('/home/claude/work/drawn/match/at.pkl','rb')); name={v:k for k,v in at.items()}
for nm,F in crew.scenes(sys.argv[1],set(sys.argv[2:])):
    print('==',nm); R={}
    for t,B in F:
        for i,b in enumerate(B):
            r=R.setdefault((i,b['person']),[]); n=name.get(b['take'],str(b['take'])).replace('act.',''); k=(n,b['mirrored'],b['number'],b['x'],b['y'])
            if r and r[-1]['n']==n and r[-1]['m']==k[1] and (k[2]-r[-1]['last'])*r[-1]['d']>=0: q=r[-1]; q['d']=q['d'] or (1 if k[2]>q['last'] else -1 if k[2]<q['last'] else 0); q['last']=k[2]; q['t1']=t; q['p1']=k[3:]
            else: r.append(dict(n=n,m=k[1],first=k[2],last=k[2],d=0,t0=t,t1=t,p0=k[3:],p1=k[3:]))
    for (i,p),r in R.items(): print(' ','LBMlbm'[p] if 0<=p<6 else p,'; '.join('%s%s #%d>%d %.2f-%.2f (%.0f,%.0f>%.0f,%.0f)'%(q['n'],'m' if q['m'] else '',q['first'],q['last'],q['t0']/1000,q['t1']/1000,*q['p0'],*q['p1']) for q in r))
