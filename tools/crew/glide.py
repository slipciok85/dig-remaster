"""feet on the ground that move: python3 glide.py bin [least] [scene ...]
A foot stands while it is not lifted. From where it was put down to where it is lifted again it must not move: whoever drifts further than "least" pixels is listed, with how fast."""
import sys,numpy as np; from crew import scenes
def look(name,F,least=2.5,UP=1.2):
    out=[]; n=max(len(B) for _,B in F)
    for k in range(n):
        T=[(t,B[k]) for t,B in F if k<len(B) and B[k]['w']>0]
        if len(T)<6: continue
        who='LBM'[T[0][1]['person']] if T[0][1]['person']<3 else str(T[0][1]['person'])
        t=np.array([q[0] for q in T]); foot=np.array([q[1]['foot'] for q in T]).reshape(-1,2,2); lift=np.array([q[1]['lift'] for q in T]); low=np.minimum(lift[:,0],lift[:,1])
        for s in (0,1):
            on=(lift[:,s]<UP)&(lift[:,s]<=low+.9); i=0
            while i<len(T):
                if not on[i]: i+=1; continue
                j=i
                while j+1<len(T) and on[j+1] and t[j+1]-t[j]<60: j+=1
                if j-i>=4:
                    p=foot[i:j+1,s]; d=np.hypot(*(p-p[0]).T); far=d.max(); m=int(d.argmax())
                    if far>=least:
                        # the time in which most of it happened
                        v=np.hypot(*(p[4:]-p[:-4]).T) if len(p)>8 else np.array([far]); a=int(v.argmax()); q=[T[i+a][1],T[min(j,i+a+4)][1]]
                        out.append((float(far),name,who,'LR'[s],int(t[i]),int(t[j]),int(t[i+a]),float(v.max()/max(.03,(t[min(j,i+a+4)]-t[i+a])/1000)),tuple(np.round(p[m]-p[0],1)),'%d#%d>%d#%d'%(q[0]['take'],q[0]['number'],q[1]['take'],q[1]['number'])))
                i=j+1
    return out
if __name__=='__main__':
    least=float(sys.argv[2]) if len(sys.argv)>2 else 2.5; only=set(sys.argv[3:]) or None; A=[]
    for name,F in scenes(sys.argv[1],only): A+=look(name,F,least)
    A.sort(reverse=True); print(len(A),'feet that drift, in',len({a[1] for a in A}),'scenes')
    for a in A: print('%5.1f %-8s %s%s stands %5d-%5d, fastest at %5d: %4.0f px/s, by %s  %s'%(a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9]))
