"puts the drawings of the strides into between.dat: packgait.py in.dat out.dat [close pairs i_j:drawings ...]"
import sys,struct,pickle,glob,os,numpy as np,cv2
sys.path[:0]=['/home/claude/work/fig','/home/claude/work/py','/home/claude/work/gait']
from view import art
import mid
def read(f):
    b=open(f,'rb').read(); assert b[:4]==b'DRB2'; na,n=struct.unpack_from('<ii',b,4); p=12; o={}
    for _ in range(n):
        i,j,fl,dx,dy=struct.unpack_from('<3H2h',b,p); q=p; p+=10
        for t in range(fl>>1): p+=12+struct.unpack_from('<I',b,p+8)[0]
        o[i,j,fl&1]=b[q:p]
    assert p==len(b); return na,o
bgr=lambda q:np.ascontiguousarray(q[...,[2,1,0,3]].astype(np.float32))
def entry(i,j,f,dx,dy,L,cen):
    "L: drawings (BGRA, x, y in the frame of i), the one next to i first"
    b=struct.pack('<3H2h',i,j,len(L)<<1|f,int(dx),int(dy))
    for q,x,y in L: z=mid.pack(q,cen)[0]; b+=struct.pack('<2H2hI',q.shape[1],q.shape[0],int(x),int(y),len(z))+z
    return b
def strides():
    from puppet import Puppet,PAD
    P={}
    for f in sorted(glob.glob('fits/*.pkl')):
        w,n=map(int,os.path.basename(f)[:-4].split('_')); off,c,p=pickle.load(open(f,'rb')); P.setdefault(w,Puppet(w)); u=P[w]; L=[]; big=(u.h+40,u.w+40)
        for t in (.25,.5,.75):
            q=u.draw(u.base+(p-u.base)*t,shape=big,shift=(-20,-20)); on=q[...,3]>8; ys,xs=np.where(on); a,b,c_,d=ys.min(),ys.max()+1,xs.min(),xs.max()+1; L.append((bgr(q[a:b,c_:d]),c_-20-PAD,a-20-PAD))
        cen=mid.palette((bgr(art(w)),bgr(art(n)))); ox,oy=map(int,off)
        if w<n: yield w,n,entry(w,n,0,ox,oy,L,cen)
        else: yield n,w,entry(n,w,0,-ox,-oy,[(q,x-ox,y-oy) for q,x,y in L[::-1]],cen)
if __name__=='__main__':
    na,o=read(sys.argv[1]); print(len(o),'pairs before')
    for i,j,e in strides(): print(i,j,'new' if (i,j,0) not in o else 'replaced',len(e)//1024,'KB'); o[i,j,0]=e
    K=pickle.load(open('net/near.pkl','rb')) if len(sys.argv)>3 else {}
    for k in sys.argv[3:]: # i_j:which of its drawings
        k,u=k.split(':'); i,j=map(int,k.split('_')); dx,dy,R=K[i,j,0]; assert i<j; cen=mid.palette((bgr(art(i)),bgr(art(j)))); e=entry(i,j,0,dx,dy,[R[int(n)] for n in u],cen); print(i,j,'net','new' if (i,j,0) not in o else 'replaced',len(e)//1024,'KB'); o[i,j,0]=e
    open(sys.argv[2],'wb').write(b'DRB2'+struct.pack('<ii',na,len(o))+b''.join(o[k] for k in sorted(o))); print(len(o),'pairs',os.path.getsize(sys.argv[2]))
