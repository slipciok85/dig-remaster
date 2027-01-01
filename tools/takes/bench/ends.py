"""python3 ends.py out.jpg costume ... : each animation once, only how every painted moment ends: above painted, below drawn"""
import sys; sys.path[:0]=['/home/claude/work/drawn/engine']
from playall import *
if __name__=='__main__':
    T=traces(); want=[int(c) for c in sys.argv[2:]]; L=[(c,S,ad) for (c,S),ad in T.items() if c in want]; L=[q for q in L if not (len(q[1])==1 and any(len(r[1])>1 and q[0]==r[0] and any(q[1][0][0]==i for i,_ in r[1]) for r in L))]
    W,H,k=int(os.environ.get('W','104')),int(os.environ.get('H','112')),float(os.environ.get('K','1.25')); most=int(os.environ.get('MOST','20')); step=300; cut=int(os.environ.get('CUT','40'))
    # one after another, and the same one twice only once
    S=[]
    for c,s,ad in L:
        s=[(i,1) for i,n in s]; o=[s[0]]
        for q in s[1:]:
            if q[0]!=o[-1][0]: o.append(q)
        for per in range(1,len(o)//2+1): # a loop once
            if o[-per:]==o[-2*per:-per]:
                while len(o)>=2*per and o[-per:]==o[-2*per:-per]: o=o[:-per]
                break
        S.append(o[:cut])
    keep=[]; seen=set()
    for q,s in sorted(zip(L,S),key=lambda v:(v[0][0],-len({i for i,_ in v[1]}))):
        new={(q[0],tuple((a[0],a[4]) for a in P[i]['parts'])) for i,_ in s}
        if new<=seen: continue
        seen|=new; keep.append((q,s))
    N,log=run([s for _,s in keep],step,W=W,H=H,ox=W//2,oy=H-12,k=k,every=18); rows=[]
    B=[]; print(len(keep),len(N),[len(n) for n in N][:5],[len(s) for _,s in keep][:5])
    for ((c,_,ad),s),n in zip(keep,N):
        mid=middle(s); up=[old(P[i],W,H,W/2,H-12,k,mid)[...,::-1].copy() for i,_ in s]; lo=[n[min(len(n)-1,j)][...,::-1].copy() for j in range(len(s))]
        for j,(i,_) in enumerate(s): cv2.putText(up[j],'+'.join(str(q[0]) for q in P[i]['parts'])[:16]+('r' if P[i]['rest'] else ''),(2,8),0,.3,(255,255,255),1)
        # the same picture twice is no news
        J=[j for j in range(len(s)) if j==0 or tuple(a[:5] for a in P[s[j][0]]['parts'])!=tuple(a[:5] for a in P[s[j-1][0]]['parts'])]; J=[(up[j],(lo+[lo[-1]])[ (J+[len(s)])[z+1] if (J+[len(s)])[z+1]<len(s) else len(s)-1 ]) for z,j in enumerate(J)]
        for b in range(0,len(J),most):
            a=np.hstack([u for u,_ in J[b:b+most]]); a=np.ascontiguousarray(a); cv2.putText(a,'c%d a%s'%(c,','.join(str(x) for x in sorted({x for x,_ in ad}))[:24]),(2,H-3),0,.34,(120,255,255),1); B.append(np.pad(np.vstack([a,np.hstack([l for _,l in J[b:b+most]])]),((0,3),(0,4),(0,0))))
    rows=[];row=[];w=0; full=W*most+4
    for b in B:
        if row and w+b.shape[1]>full: rows.append(np.hstack(row)); row=[];w=0
        row.append(b); w+=b.shape[1]
    if row: rows.append(np.hstack(row))
    rows=[np.pad(r,((0,0),(0,full-r.shape[1]),(0,0))) for r in rows]; per=max(1,int(os.environ.get('HIGH','1500'))//rows[0].shape[0]) if rows else 1
    for n_ in range(0,len(rows),per): I=np.vstack(rows[n_:n_+per]); f=sys.argv[1].replace('.jpg','%d.jpg'%(n_//per)); cv2.imwrite(f,I,[1,88]); print(f,I.shape,flush=True)
    print(len(keep),'animations'); open('/tmp/play.log','w').write(log)
