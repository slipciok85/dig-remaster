import sys,os,pickle; sys.path[:0]=['/home/claude/work/crew','/home/claude/work/drawn','/home/claude/work/pup']
import crew,numpy as np
# detour.py bin [least]: somebody who is shown drawings that lie outside of those that the pictures of the scene ask for
import acttable; from acts import load
T,clips=acttable.parts(); art={}
for t in T:
    for m in t['moments']: art.setdefault((t['art'],t['person']),[]).append((clips[m[0]],m[1]))
_,P=load(); at=pickle.load(open('/home/claude/work/drawn/match/at.pkl','rb')); name={v:k for k,v in at.items()}; least=float(sys.argv[2]) if len(sys.argv)>2 else 12
S={}; k=None
for l in open('/home/claude/work/crew/all.txt'):
    w=l.split()
    if w[0]=='S': k=w[1]; S[k]=[]
    elif w[0]=='P': S[k].append((float(w[1]),int(w[2])))
    elif w[0]=='E': S[k].append((float(w[1]),None))
out=[]
for nm,F in crew.scenes(sys.argv[1]):
    L=S[nm]; want={}
    for (t0,p),(t1,_) in zip(L[:-1],L[1:]):
        for (a,*_) in P[p]['parts']:
            for per in range(6):
                for c,n in art.get((a,per),[]): want.setdefault((per,c),[]).append((t0,t1,n))
    V={}
    for t,B in F:
        for i,b in enumerate(B):
            n=name.get(b['take'],'')
            if not n.startswith('act.') or b['person']>5: V.setdefault((i,b['person']),[]).append(None) if V.get((i,b['person']),[0])[-1] is not None else None; continue
            c=n[4:]; v=V.setdefault((i,b['person']),[])
            if v and v[-1] and v[-1][0]==c: q=v[-1]; q[2]=t; q[3]=min(q[3],b['number']); q[4]=max(q[4],b['number'])
            else: v.append([c,t,t,b['number'],b['number']])
    for (i,per),v in V.items():
        for q in v:
            if not q: continue
            c,t0,t1,lo,hi=q; W=[n for a,b_,n in want.get((per,c),[]) if a<=t1+900 and b_>=t0-500]
            if not W: out.append((99,nm,'LBMlbm'[per],c,'not asked for',lo,hi,round(t0/1000,2),round(t1/1000,2))); continue
            d=max(min(W)-lo,hi-max(W))
            if d>least: out.append((d,nm,'LBMlbm'[per],c,(min(W),max(W)),lo,hi,round(t0/1000,2),round(t1/1000,2)))
out.sort(key=lambda q:-q[0]); print(len(out)); print('\n'.join(str(q) for q in out[:120]))
