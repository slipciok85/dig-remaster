"feet, knees, hips and head of a take in the pixels of the paintings, from the ground point of the game"
import numpy as np,sys; sys.path.insert(0,'/home/claude/work/drawn')
from scipy.ndimage import gaussian_filter1d as gf, median_filter as mf
import takes
WIDE=1.052
def load(film,p,s):
    z=takes.get(film,p,s); T=z['T']; sy=float(z['sy']); sx=sy*WIDE; r=z['root']; t=T.copy(); t[...,0]=(T[...,0]-r[0])*sx; t[...,1]=(T[...,1]-r[1])*sy; t[...,2]*=sx; t[...,:3]=gf(mf(t[...,:3],(3,1,1)),.6,axis=0); return z['P'],t,r,sx,sy
if __name__=='__main__':
    P,t,r,sx,sy=load(*sys.argv[1:4]); np.set_printoptions(linewidth=250,suppress=True)
    a,b=(int(x) for x in sys.argv[4:6]) if len(sys.argv)>4 else (0,len(P))
    print('  f | L heel x y toe x y ankle x y | R heel x y toe x y ankle x y | hip x y nose x y')
    for i in range(a,b): f=t[i]; print('%3d'%i,*['%5.0f'%v for j in (29,31,27) for v in f[j,:2]],'|',*['%5.0f'%v for j in (30,32,28) for v in f[j,:2]],'|','%5.0f %5.0f'%tuple(f[[23,24],:2].mean(0)),'%5.0f %5.0f'%tuple(f[0,:2]))
