"adds what near.py drew to between.dat and puts the pairs in order, the most frequent ones first: packnear.py in.dat out.dat poses.txt [i_j_f:which ...]   which: some of 0123, or - for none"
import sys,struct,pickle,glob,os,collections,zlib,numpy as np
sys.path[:0]=['/home/claude/work/fig','/home/claude/work/py','/home/claude/work/gait']
from view import art
import mid
from packgait import read,entry,bgr,strides
from missing import read as changes
def good(v,tear,off,shape): return v[0]<tear and v[1]<off and v[2]<shape
def choose(b):
    "which of the four are fit to be seen"
    o=''
    if good(b[0],.02,.27,.09): o+='0'
    m=[n for n in (1,2) if good(b[n],.016,.34,.085)]
    if m: o+=str(min(m,key=lambda n:b[n][0]*4+b[n][1]+b[n][2]*2+(n==2)*.03))
    if good(b[3],.026,.30,.085): o+='3'
    return o
def counts(f):
    c=collections.Counter()
    for room,who,cost,(ta,A),(tb,D),st,mov in changes(f):
        if len(A)==len(D):
            for a,b in zip(A,D):
                if (a[0],a[1])!=(b[0],b[1]): c[min(a[0],b[0]),max(a[0],b[0]),int(a[1]!=b[1])]+=1
    return c
if __name__=='__main__':
    na,o=read(sys.argv[1]); own=dict((tuple(map(int,k.split(':')[0].split('_'))),k.split(':')[1]) for k in sys.argv[4:]); n0=len(o); C=counts(sys.argv[3]); H=collections.Counter()
    for f in sorted(glob.glob('net/*.pkl')):
        k=tuple(map(int,os.path.basename(f)[:-4].split('_'))); 
        if k in o and k not in own: continue
        dx,dy,R,b=pickle.load(open(f,'rb')); R=[(np.frombuffer(zlib.decompress(z),np.uint8).reshape(sh).astype(np.float32),x,y) for z,sh,x,y in R]; u=own.get(k,choose(b)); u='' if u=='-' else u; H[u]+=1
        if u: i,j,fl=k; o[k]=entry(i,j,fl,dx,dy,[R[int(n)] for n in u],mid.palette((bgr(art(i)),bgr(art(j)))))
    for i,j,e in strides(): o[i,j,0]=e   # the wide strides are better moved by their limbs
    print(n0,'->',len(o),'pairs; chosen',dict(H)); L=sorted(o,key=lambda k:(-C.get(k,0),k)); open(sys.argv[2],'wb').write(b'DRB2'+struct.pack('<ii',na,len(o))+b''.join(o[k] for k in L)); print(os.path.getsize(sys.argv[2]))
