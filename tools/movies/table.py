# the middle frame of the movies: one line for every shot, and never another one while the same picture goes on
import numpy as np,cv2; from shots import *
FIX={('sq1',3541):1,('sq1',3393):2,('sq1',2646):8,('sq13',1):3,('sq13',13):3,('sq13',16):3,('sq13',130):4,('sq13',143):4,('sq4',1):9,('sq4',60):9,('sq4',53):16,('sq4',106):16}
def small(M,i): return cv2.resize(pic(M,i),(40,25),interpolation=cv2.INTER_AREA).astype(np.float32)
def same(M,a,b): # is it the same place and size of picture?
    x,y=small(M,a),small(M,b); x-=x.mean((0,1)); y-=y.mean((0,1)); return float((x*y).sum()/np.sqrt((x*x).sum()*(y*y).sum()+1))
OUT={}; W=[]
for n in K:
    M=movie(n); S=shots(n); o=[]
    for s,e,t,g in S:
        t=FIX.get((n,s),t); mid=(s+min(e,len(M)))//2; hit=None
        for p in o: # again the shot of before
            c=max(same(M,p[2],s+1),same(M,p[2],mid),same(M,p[3],s+1))
            if c>.93: hit=p; break
        if hit and hit[1]!=t: W.append((n,s,t,'->',hit[1])); t=hit[1]
        o.append([s,t,mid,min(e,len(M))-1])
    q=[]
    for s,t,_,_ in o:
        if not q or q[-1][1]!=t: q.append((s,t))
    OUT[n]=q
for w in W: print(*w)
print(sum(map(len,OUT.values())),'changes of the frame'); import pickle; pickle.dump(OUT,open('table.pkl','wb'))
