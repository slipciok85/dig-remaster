"""how fast somebody is really shown: python3 hasty.py bin [least] -> stretches in which he goes through the drawings more than "least" times as fast as they were drawn, for longer than an eighth of a second"""
import sys,os,pickle; sys.path[:0]=['/home/claude/work/crew','/home/claude/work/drawn','/home/claude/work/pup']
import crew,numpy as np
os.chdir('/home/claude/work/drawn'); import natural,seq
at=pickle.load(open('match/at.pkl','rb')); name={v:k for k,v in at.items()}; least=float(sys.argv[2]) if len(sys.argv)>2 else 2.4; W={}
def when(c):
    if c not in W:
        n=len(np.load('av1/act.%s.npz'%c)['J'])
        W[c]=np.arange(n)*1. if '_br' in c else np.asarray(natural.drawings(c,np.load('t/act/%s.npz'%c)['new'],n),float)
    return W[c]
if __name__=='__main__':
    slow={k if isinstance(k,str) else '%d_%d'%k for k in getattr(seq,'SLOWER',{})}; out=[]
    for nm,F in crew.scenes(sys.argv[1]):
        T={}
        for t,B in F:
            for i,b in enumerate(B):
                n=name.get(b['take'],''); 
                if n.startswith('act.'): T.setdefault((i,b['person']),[]).append((t,n[4:],when(n[4:])[min(b['number'],len(when(n[4:]))-1)]))
        for (i,p),v in T.items():
            k=0
            while k<len(v)-1:
                j=k; 
                while j+1<len(v) and v[j+1][1]==v[k][1]: j+=1
                t=np.array([q[0] for q in v[k:j+1]]); m=np.array([q[2] for q in v[k:j+1]])
                if len(t)>9:
                    d=np.abs(np.diff(m)); d=np.where(d>24,0,d); g=np.concatenate([[0],np.cumsum(d)]) # over the end of a film that begins as it ends: nothing is seen of that
                    s=(g[8:]-g[:-8])/48/((t[8:]-t[:-8])/1000); on=s>least; a=0
                    while a<len(on):
                        if on[a]:
                            z=a
                            while z+1<len(on) and on[z+1]: z+=1
                            out.append((float(s[a:z+1].max()),nm+('*' if nm in slow else ''),'LBMlbm'[p],v[k][1],round(t[a]/1000,2),round(t[min(z+8,len(t)-1)]/1000,2),round((g[min(z+8,len(m)-1)]-g[a])/48,2))); a=z
                        a+=1
                k=j+1
    out.sort(key=lambda q:-q[0]); print(len(out),'stretches in',len({q[1] for q in out}),'scenes'); print('\n'.join('%.1f %-8s %s %-22s %.2f-%.2f  %.2f s as drawn'%q for q in out[:130]))
