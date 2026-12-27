"which changes of a pose have no drawings in between, by how often they are seen: missing.py /tmp/poses.txt [least]"
import sys,re,collections
from view import poses
def read(f):
    for l in open(f):
        q=l.rstrip('\n').split('|')
        if len(q)!=4: continue
        room,who,c=map(int,q[0].split()); st,mov=map(int,q[3].split()); S=[]
        for s in q[1:3]:
            tools='tools' in s; P=[(int(a),bool(f_),float(x),float(y),float(z),int(cut)) for a,f_,x,y,z,cut in re.findall(r'(\d+)(f?)@(-?[\d.]+),(-?[\d.]+)\*([\d.]+)/(\d+)',s)]; S.append((tools,P))
        yield room,who,c,S[0],S[1],st,mov
if __name__=='__main__':
    kind={p['c']:p['kind'] for p in poses()}; N=collections.Counter(); why={}; tot=done=same=0
    for room,who,c,(ta,A),(tb,B),st,mov in read(sys.argv[1]):
        if kind.get(c)!=2: continue
        tot+=1
        if st: done+=1; continue
        if len(A)==len(B) and all(a[0]==b[0] and a[1]==b[1] for a,b in zip(A,B)): same+=1; continue
        key=(tuple((a[0],a[1]) for a in A),tuple((b[0],b[1]) for b in B)); N[key]+=1; why.setdefault(key,(c,room,ta or tb,len(A),len(B),A,B,mov))
    print('changes',tot,'with drawings',done,'the same drawing',same,'without',sum(N.values()),'kinds',len(N))
    for k,n in N.most_common(int(sys.argv[2]) if len(sys.argv)>2 else 80):
        c,room,t,la,lb,A,B,mov=why[k]; f=lambda K:'+'.join(f'{a}{"f" if fl else ""}' for a,fl in K); d=max(abs(a[2]-b[2]) for a,b in zip(A,B)) if A and B else 0; e=max(abs(a[3]-b[3]) for a,b in zip(A,B)) if A and B else 0
        print(n,'costume',c,'room',room,f(k[0]),'->',f(k[1]),'tools' if t else '','walks' if mov else '','scale %.2f %.2f'%(A[0][4],B[0][4]) if A and B else '','off %.0f %.0f'%(d,e))
