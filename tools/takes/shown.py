"""how long the game really takes from one drawing of a film to the next one: python3 shown.py bin -> match/shown.pkl, clip -> {number: seconds until the next number, where it is slowest}
From what the simulator has played, see tools/crew. Whoever rests is not counted."""
import sys,pickle,collections; sys.path[:0]=['/home/claude/work/crew','/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np
D_='/home/claude/work/drawn/'
if __name__=='__main__':
    import crew; at=pickle.load(open(D_+'match/at.pkl','rb')); name={i:n[4:] for n,i in at.items() if n.startswith('act.')}; own={}; S={}; slow=collections.Counter()
    for nm,F in crew.scenes(sys.argv[1]):
        L={}
        for t,B in F:
            for b in B: L.setdefault((b['person'],b['glass']),[]).append((t,b['take'],b['number']))
        for q in L.values():
            R=[] # one entry for each drawing: when it came
            for t,k,n in q:
                if not R or R[-1][1:]!=(k,n): R.append((t,k,n))
            for (t0,k0,n0),(t1,k1,n1),(t2,k2,n2) in zip(R,R[1:],R[2:]):
                if not k0==k1==k2 or k1 not in name or (n1-n0)*(n2-n1)<=0: continue # he goes on, the same way
                c=name[k1]; T=(t2-t1)/1e3
                if T>.30: continue
                if c not in own: z=np.load(D_+'t/act/%s.npz'%c)['new']; own[c]={int(k):i for i,k in reversed(list(enumerate(z))) if k>=0}
                o=sorted(own[c]); lo,hi=sorted((n1,n2)); S.setdefault(c,{}); each=T/(hi-lo)
                for k in range(lo,hi): S[c][k]=max(S[c].get(k,0.),each)
                if T>.05: slow[c]+=T
    # from the packed drawings to those of the film
    R={}
    for c,U in S.items():
        o=sorted(own[c])
        for a,b in zip(o[:-1],o[1:]):
            v=[U[k] for k in range(a,b) if k in U]
            if v: i,j=sorted((own[c][a],own[c][b])); T=np.mean(v)*(b-a); [R.setdefault(c,{}).__setitem__(n,float(T/(j-i))) for n in range(i,j)]
    pickle.dump(R,open(D_+'match/shown.pkl','wb')); print(len(R),'films; seconds of drawings that stay longer than .05:',[(c,round(v,1)) for c,v in slow.most_common(60)])
