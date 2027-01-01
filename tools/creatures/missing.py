"""which pictures of the creatures nobody has painted yet: python3 missing.py dump"""
import sys,numpy as np
import bpose
from dump import safe,key32
if __name__=='__main__':
    _,_,_,P,_=bpose.read(); K={(p['c'],p['key']) for p in P}; N={}
    for p in P: N[p['c']]=N.get(p['c'],0)+1
    R=safe(sys.argv[1])
    for c in sorted(R):
        u=[i for i,l in enumerate(R[c]) if (c,key32(c,l[3],l[4],l[1],l[2])) not in K]
        print(c,'pictures',len(R[c]),'painted in the file',N.get(c,0),'NOT painted',len(u),'animations',sorted({R[c][i][0]%1000 for i in u}),'pixels',sorted(int(R[c][i][4].sum()) for i in u)[:12])
