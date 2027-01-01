"""the figures of each film, one by one: python3 takes.py film ... -> fig/<film>_<person>_<sight>.npz
P n x h x w x 4 (straight), root (u, v) the point on the ground that the game means, sx, sy from here to the paintings of the game, T the body tracker"""
import sys,os; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2
from key import *
four=('front','slant','back','behind'); at4=(.115,.37,.635,.885)
def row(p): return [(p,s,x) for s,x in zip(four,at4)]
def three(s,at=(.18,.5,.82)): return [(p,s,x) for p,x in zip(('low','brink','maggie'),at)]
CLIPS={'low_side_a':[('low','side',.5)],'low_walk4':row('low'),'brink_walk4':row('brink'),'mag_walk4':row('maggie'),'side_walk_bm':[('brink','side',.27),('maggie','side',.75)],'side_run3':three('side',(.18,.51,.84)),'low_run4':row('low'),
 'turn_fb3':three('front'),'turn_bf3':three('behind'),'run_front3':three('front'),'idle_front3':three('front'),'idle_slant3':three('slant'),'idle_side3':three('side',(.18,.51,.84)),'idle_back3':three('back'),'idle_behind3':three('behind'),'run_slant3':three('slant'),'run_side3':three('side',(.18,.51,.84)),'run_back3':three('back'),'run_behind3':three('behind'),'talk_front3':three('front'),'talk_slant3':three('slant'),'talk_side3':three('side',(.18,.51,.84)),'talk_front4':three('front'),'talk_slant4':three('slant'),'talk_side4':three('side',(.18,.51,.84))}
_c={}
def arts():
    if not _c:
        from make import Suits
        import low,brink,maggie
        S=Suits(new=True)
        for n,m in (('low',low),('brink',brink),('maggie',maggie)):
            for s in ('front','slant','side','back','behind'): c=getattr(m,s); a=S.art(c['art'],0); ys,xs=np.nonzero(a[...,3]>127); _c[n,s]=dict(box=(xs.min(),ys.min(),xs.max()+1,ys.max()+1),middle=c['middle'],sole=c['sole'],mirror=bool(c.get('mirror')),art=c['art'],w=a.shape[1])
    return _c
def split(C,film):
    "C n x h x w x 4 -> per figure its own, cropped"
    n,h,w=C.shape[:3]; F=CLIPS[film]; cx=np.array([x*w for _,_,x in F]); out=[np.zeros_like(C) for _ in F] if len(F)>1 else [C]; seen=cx.copy()
    if len(F)>1:
        for i in range(n):
            q,l,s,ce=cv2.connectedComponentsWithStats((C[i,...,3]>0).astype(np.uint8),connectivity=8)
            own=np.zeros(q,int)-1
            for k in range(1,q): own[k]=np.argmin(np.abs(ce[k,0]-seen))
            for j in range(len(F)):
                m=(own[l]==j)&(l>0); out[j][i][m]=C[i][m]
                big=[k for k in range(1,q) if own[k]==j and s[k,4]>4000]
                if big: seen[j]=.7*seen[j]+.3*np.mean([ce[k,0] for k in big])
    return out
def make(film):
    import pose
    import key; C=key.film(film)
    for (p,s,x),Q in zip(CLIPS[film],split(C,film)):
        a=Q[...,3].max(0)>0; ys,xs=np.nonzero(a); y0,y1,x0,x1=max(0,ys.min()-4),min(a.shape[0],ys.max()+5),max(0,xs.min()-4),min(a.shape[1],xs.max()+5); P=Q[:,y0:y1,x0:x1].copy()
        c=arts()[p,s]; ys,xs=np.nonzero(P[0,...,3]>127); b=(xs.min(),ys.min(),xs.max()+1,ys.max()+1); A=c['box']; sx,sy=(A[2]-A[0])/(b[2]-b[0]),(A[3]-A[1])/(b[3]-b[1]); root=((c['middle']-A[0])/sx+b[0],(c['sole']-A[1])/sy+b[1])
        T=pose.track(P); np.savez_compressed(f'fig/{film}_{p}_{s}.npz',P=P,T=T,root=root,sx=sx,sy=sy,at=(x0,y0)); print(film,p,s,P.shape,'root %.1f %.1f'%root,'sx %.4f sy %.4f ratio %.3f'%(sx,sy,sx/sy),flush=True)
def get(film,p,s): return np.load(f'/home/claude/work/drawn/fig/{film}_{p}_{s}.npz')
if __name__=='__main__':
    for f in sys.argv[1:]: make(f)
