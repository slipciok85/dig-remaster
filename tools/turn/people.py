"are the drawings between two poses of the people whole? outline and loose bits against the two paintings"
import sys; sys.path[:0]=['/home/claude/work/gait','/home/claude/work/turn']
import struct,zlib,numpy as np,cv2,pickle
from view import arts,art,bg
def outline(q):
    m=(cv2.resize(q[...,3].astype(np.float32),None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA)>127).astype(np.uint8); c,_=cv2.findContours(m,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE); return sum(cv2.arcLength(k,True) for k in c),sum(1 for k in c if 2<len(k)<24),int(m.sum())
def drawings(f=__import__('os').environ.get('BETWEEN','/home/claude/work/testdata/between.dat'),want=None):
    b=open(f,'rb').read(); na,n=struct.unpack_from('<ii',b,4); p=12
    for r in range(n):
        i,j,fl,dx,dy=struct.unpack_from('<3H2h',b,p); p+=10; D=[]
        for t in range(fl>>1):
            w,h,x,y,size=struct.unpack_from('<2H2hI',b,p); d=b[p+12:p+12+size]; p+=12+size
            if want is not None and (i,j,fl&1) not in want: continue
            k=d[0]; pal=np.frombuffer(d[1:1+3*k],np.uint8).reshape(k,3); z=np.frombuffer(zlib.decompress(d[1+3*k:]),np.uint8); A=(z[w*h:].reshape(h,w)*17).astype(np.float32); c=pal[z[:w*h].reshape(h,w)].astype(np.float32); D.append((np.dstack([c*(A[...,None]/255),A]),x,y))
        if want is None or (i,j,fl&1) in want: yield r,i,j,fl&1,dx,dy,D
if __name__=='__main__':
    O={}; V=[]
    def o(i):
        if i not in O: O[i]=outline(art(i)) if arts()[i][1] else (1e-3,0,1)
        return O[i]
    for r,i,j,fl,dx,dy,D in drawings():
        a,c=o(i),o(j)
        for t,(q,x,y) in enumerate(D):
            u=(t+1)/(len(D)+1); s=outline(q); ref=max(a[0],c[0]); V.append(((s[0]-ref)/max(60,ref),s[1]-max(a[1],c[1]),s[2]/(a[2]*(1-u)+c[2]*u),r,i,j,fl,t,len(D)))
    v=np.array([x[:3] for x in V]); print(len(V),'drawings'); 
    for n,k in enumerate(('longer outline','loose bits','size')): print(k,[round(float(np.quantile(v[:,n],q)),3) for q in (0,.02,.5,.9,.95,.98,1)])
    V.sort(key=lambda x:-(x[0]+.03*x[1]+abs(x[2]-1))); pickle.dump(V,open('/tmp/people.pkl','wb'))
    for x in V[:25]: print([round(k,3) for k in x])
