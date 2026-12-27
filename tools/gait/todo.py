"the missing pairs as lines for near.py, the most frequent first: todo.py poses.txt least_count > list   (i j flip dx dy count likeness)"
import sys,collections,numpy as np
from missing import read
from ahead import B
from view import arts,poses
kind={p['c']:p['kind'] for p in poses()}; A_=arts()
def mask(i): return A_[i][1][0][...,3]>127
def like(i,j,f,dx,dy):
    a,b=mask(i),mask(j); b=b[:,::-1] if f else b; x0,y0=min(0,dx),min(0,dy); W=max(a.shape[1],dx+b.shape[1])-x0; H=max(a.shape[0],dy+b.shape[0])-y0; P=np.zeros((H,W),bool); Q=P.copy(); P[-y0:-y0+a.shape[0],-x0:-x0+a.shape[1]]=a; Q[dy-y0:dy-y0+b.shape[0],dx-x0:dx-x0+b.shape[1]]=b; return (P&Q).sum()/(P|Q).sum()
def todo(f,scale=True):
    N=collections.defaultdict(list); 
    for room,who,c,(ta,A),(tb,D),st,mov in read(f):
        if kind.get(c)!=2 or st or ta or tb or len(A)!=len(D) or not A: continue
        if any(abs(a[2]-b[2])>24 or abs(a[3]-b[3])>24 or abs(a[4]-b[4])>.02 or a[5] or b[5] for a,b in zip(A,D)): continue
        for a,b in zip(A,D):
            if (a[0],a[1])==(b[0],b[1]): continue
            if a[0]>b[0]: a,b=b,a
            i,fa,ax,ay=a[:4]; j,fb,bx,by=b[:4]; s=a[4]; wi,wj=A_[i][2],A_[j][2]; dx=(bx-ax)/s*8 if not fa else (ax-bx)/s*8+wi-wj; dy=(by-ay)/s*8; k=(i,j,int(fa!=fb))
            if k not in B: N[k].append((dx,dy,c))
    return N
if __name__=='__main__':
    N=todo(sys.argv[1]); least=int(sys.argv[2]) if len(sys.argv)>2 else 1
    for k,L in sorted(N.items(),key=lambda q:-len(q[1])):
        if len(L)<least or A_[k[0]][1] is None or A_[k[1]][1] is None: continue
        dx,dy=(int(round(np.median([q[n] for q in L]))) for n in (0,1)); print(*k,dx,dy,len(L),'%.2f'%like(*k,dx,dy))
