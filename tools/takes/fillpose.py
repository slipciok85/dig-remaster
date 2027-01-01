"""pictures of the game for which suits.dat has no pose -> poses that show what the ones beside them show: python3 fillpose.py suits.dat out dump
The engine takes the pose that is most like a picture it does not know. That goes wrong where dust, light or a creature is in the picture, too: he turned to and fro in front of the plate"""
import sys,struct,zlib,collections,os; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np
import ridge,seq
from addpose import key,glance
from seq import people
# the suits: costume -> (pictures, painting, place)
SUIT={1:[((2,3),2,-18.,-62.),((*range(4,15),*range(18,31),*range(33,38)),3,-17.,-64.),(range(38,43),2,-18.,-62.),(range(48,52),5,-20.,-60.),(range(52,56),4,None,None)],
 8:[(range(0,5),26,-15.,-43.),(range(5,8),30,-13.,-43.),(range(8,15),29,-17.,-42.),(range(15,20),28,-23.,-43.),(range(20,26),27,-32.5,-39.5),(range(28,34),27,-33.,-40.),((47,48),26,-15.,-43.)]}
def poses(b):
    cls=np.frombuffer(b,np.uint8,256,772); o=1028; n,=struct.unpack_from('<I',b,o); o+=4
    for _ in range(n): w,h,s,z=struct.unpack_from('<4I',b,o); o+=16+z
    c0,wh,pk=struct.unpack_from('<3I',b,o); m=zlib.decompress(b[o+12:o+12+pk]); d=0; P=[]
    for _ in range(c0):
        a=d; co,w,h,x,y,k,parts=struct.unpack_from('<6iI',m,d); d+=28; L=[struct.unpack_from('<i3f2i',m,d+24*j) for j in range(parts)]; d+=24*parts; ke,=struct.unpack_from('<I',m,d); look=np.frombuffer(m,np.uint8,80,d+4); d+=84; r=m[d]; d+=1; mask=m[d:d+(w*h+7)//8] if r else None; d+=(w*h+7)//8 if r else 0
        P.append(dict(costume=co,w=w,h=h,x=x,y=y,kind=k,parts=L,key=ke,look=look,rest=mask))
    return cls,o,c0,m,b[o+12+pk:],P
def main(src,dst,dump):
    b=open(src,'rb').read(); cls,o,c0,m,tail,P=poses(b); R=ridge.pictures(dump); by={(p['costume'],p['key']) for p in P}; of=collections.defaultdict(list); new=[]; told=collections.Counter()
    for p in P: of[p['costume']].append(p)
    for c in sorted(seq.real()):
        if c not in of or c in (14,15,16,17,18): continue
        own_={i:(a,x,y) for I,a,x,y in SUIT.get(c,()) for i in I}
        for i,k in enumerate(seq.played(c)):
            if (c,k) in by or (c,k) not in R: continue
            x,y,px,on=R[c,k]; h,w=on.shape; q_=np.where(on,cls[px],0).astype(np.uint8); assert key(q_,c,w,h,x,y)==k
            if i in own_:
                a,ax,ay=own_[i]
                if ax is None: ref=next(p for p in of[c] if any(q[0]==a for q in p['parts'])) if any(q[0]==a for p in of[c] for q in p['parts']) else None; L=ref['parts'] if ref else [(a,-19.,-62.,1.,0,0)]
                else: L=[(a,ax,ay,1.,0,0)]
                kind,rest=0,None
            else: # exactly what the engine would take, if it is as good as the same
                own=people(px,on,c)
                if sum(int(v.sum()) for v in own.values())<100: continue
                lk=np.frombuffer(glance(q_),np.uint8); best=None
                for p in of[c]:
                    df=lk!=p['look']; z=(lk==0)|(p['look']==0); s=(lk==1)|(p['look']==1); off=abs(w-p['w'])+abs(h-p['h'])+abs(x-p['x'])+abs(y-p['y'])+int((df*np.where(z,2,np.where(s,3,1))).sum())
                    if best is None or off<best[0]: best=(off,p)
                off,p=best
                if off>16: told['%d: nothing like it'%c]+=1; continue
                L=p['parts']; kind=p['kind']; rest=p['rest'] if p['rest'] is not None and (p['w'],p['h'])==(w,h) else None
                if p['rest'] is not None and rest is None:
                    r=on.copy()
                    for v in own.values(): r&=~v
                    rest=np.packbits(r.astype(np.uint8).ravel(),bitorder='little').tobytes() if r.any() else None
            new.append(struct.pack('<6iI',c,w,h,x,y,kind,len(L))+b''.join(struct.pack('<i3f2i',*q) for q in L)+struct.pack('<I',k)+glance(q_)+(b'\1'+rest if rest is not None else b'\0')); by.add((c,k)); told[c]+=1
    m+=b''.join(new); z=zlib.compress(m,9); open(dst+'.part','wb').write(b[:o]+struct.pack('<3I',c0+len(new),len(m),len(z))+z+tail); os.replace(dst+'.part',dst); print(c0,'+',len(new),'poses',dict(told))
if __name__=='__main__': main(*sys.argv[1:4])
