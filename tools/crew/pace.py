"""stop and go: python3 pace.py bin [scene ...]
How much the drawing of everybody changes from one frame to the next one; a movement that halts for a moment and goes on is what the eye sees as a stutter. Listed: moves of less than a quarter of a second between two stops, and stops of less than 0.12 s between two moves."""
import sys,numpy as np; from crew import scenes
def runs(on,t):
    o=[]; i=0
    while i<len(on):
        j=i
        while j+1<len(on) and on[j+1]==on[i]: j+=1
        o.append((bool(on[i]),i,j,t[j]-t[i]+(t[1]-t[0]))); i=j+1
    return o
def look(name,F):
    out=[]; n=max(len(B) for _,B in F)
    for k in range(n):
        T=[(t,B[k]) for t,B in F if k<len(B) and B[k]['w']>0]
        if len(T)<8: continue
        who='LBM'[T[0][1]['person']] if T[0][1]['person']<3 else str(T[0][1]['person']); t=np.array([q[0] for q in T],float); a=np.array([(q[1]['take'],q[1]['number'],q[1]['acts']) for q in T])
        ch=np.r_[False,(a[1:,0]!=a[:-1,0])|(a[1:,1]!=a[:-1,1])]&(a[:,2]>0) # another drawing
        # how long each drawing stays while he moves
        idx=np.nonzero(ch)[0]
        if len(idx)<3: continue
        gaps=np.diff(t[idx]); moving=gaps<260; st=[(t[idx[i]],gaps[i]) for i in range(len(gaps)) if 45<=gaps[i]<260]
        out.append((name,who,len(idx),float(np.sum([g for _,g in st])),st))
    return out
if __name__=='__main__':
    only=set(sys.argv[2:]) or None; A=[]
    for name,F in scenes(sys.argv[1],only): A+=look(name,F)
    A.sort(key=lambda q:-q[3]); print(sum(q[3] for q in A)/1000,'s of drawings that stay too long, of',len(A),'people')
    for q in A[:int(60)]: print('%-8s %s %4d drawings, %.2f s slow: %s'%(q[0],q[1],q[2],q[3]/1000,' '.join('%.1f/%d'%(a/1000,g) for a,g in q[4][:26])))
