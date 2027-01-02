"which drawings of the acting films the game shows"
import struct,sys,pickle,numpy as np
from takes import *
def parts(T):
    f=T.f; f.seek(T.tables_end); R=lambda fmt:struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt))); P={}
    for _ in range(R('I')[0]):
        art=R('i')[0]; does,person,sight,mir=R('4B'); base=R('i')[0]; w,ax,ay,ab=R('4f'); M=[]
        for _ in range(R('H')[0]): a,n,s=R('3H'); x,y,z=R('3f'); M.append((a,n,s,x,y,z))
        k=R('H')[0]; R('%dh'%k); P[art]=dict(does=does,person=person,sight=sight,mir=mir,base=base,M=M)
    B=[]
    for _ in range(R('H')[0]): v=R('6H'); B.append(v+R('2f'))
    S=[]
    for _ in range(R('H')[0]):
        c=R('H')[0]; K=[R('IB') for _ in range(R('H')[0])]; S.append((c,K))
    return P,B,S
if __name__=='__main__':
    T=Takes(); P,B,S=parts(T); print(len(P),'paintings',len(B),'bridges',len(S),'scores')
    import collections; D=collections.defaultdict(list); first=collections.defaultdict(list)
    for a,p in P.items():
        for k,m in enumerate(p['M']): D[m[0]].append((m[1],a,k)); 
    for i in [int(z) for z in sys.argv[1:]]:
        q=sorted(D[i]); print(i,'best of:',sorted(set(n for n,a,k in q if k==0)),'| also:',sorted(set(n for n,a,k in q if k>0))[:60]); print('   bridges over it',[b for b in B if b[4]==i][:4],'from it',[b[:5] for b in B if b[0]==i][:6],'to it',[b[:5] for b in B if b[2]==i][:6])
