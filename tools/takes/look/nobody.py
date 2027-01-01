"pictures without a pose that show nobody: what would the engine take for them?"
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup','/home/claude/work/crew','/home/claude/work/beasts']
import seq,numpy as np,collections,struct,zlib
from poses import people
from addpose import glance
b=open('/home/claude/work/testdata/suits.dat','rb').read(); cls=np.frombuffer(b[772:1028],np.uint8); o=1028; n,=struct.unpack_from('<I',b,o); o+=4
for _ in range(n): w,h,s,z=struct.unpack_from('<4I',b,o); o+=16+z
c0,wh,pk=struct.unpack_from('<3I',b,o); m=zlib.decompress(b[o+12:o+12+pk]); d=0; P=[]
for i in range(c0):
    co,w,h,x,y,k,parts=struct.unpack_from('<6iI',m,d); d+=28; L=[struct.unpack_from('<i3f2i',m,d+24*j) for j in range(parts)]; d+=24*parts; key,=struct.unpack_from('<I',m,d); look=np.frombuffer(m[d+4:d+84],np.uint8); d+=84; r=m[d]; d+=1
    if r: d+=(w*h+7)//8
    P.append((co,key,x,y,w,h,k&255,L,look,bool(r)))
by={(p[0],p[1]):p for p in P}; of=collections.defaultdict(list)
for i,p in enumerate(P): of[p[0]].append(i)
R=__import__('ridge').pictures('match/rm_all'); T=collections.defaultdict(list); nine=collections.Counter(p[0] for p in P if p[6]==9); empty=collections.Counter(p[0] for p in P if not p[7] and p[6]!=9)
print('kind 9:',dict(nine)); print('no parts:',dict(empty))
for c in sorted(seq.real()):
    if c not in of: continue
    for i,k in enumerate(seq.played(c)):
        if (c,k) in by or (c,k) not in R: continue
        x,y,px,on=R[c,k]; own=people(px,on,c); who=sum(int(own[p].sum()) for p in own)
        if who>=100 or not on.any(): continue
        lk=np.frombuffer(glance(np.where(on,cls[px],0).astype(np.uint8)),np.uint8); h,w=on.shape; best=None
        for j in of[c]:
            q=P[j]; off=abs(w-q[4])+abs(h-q[5])+abs(x-q[2])+abs(y-q[3]); df=lk!=q[8]; z=(lk==0)|(q[8]==0); sk=(lk==1)|(q[8]==1); off+=int((df*np.where(z,2,np.where(sk,3,1))).sum())
            if best is None or off<best[0]: best=(off,j)
        q=P[best[1]]; T[c].append((i,int(on.sum()),who,best[0],q[6],[z[0] for z in q[7]]))
for c,L in T.items(): print(c,len(L),'pictures:',L[:14],'...' if len(L)>14 else '')
for p in P:
    if not p[7] and p[6]!=9 and p[0] in (117,214): print(p[0],p[2:7],'rest',p[9])
