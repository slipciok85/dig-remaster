"walks: stand, set out, cycle, stop with either foot"
import sys; sys.path.insert(0,'/home/claude/work/drawn')
from loops import *
WALK={('low','side'):'low_side_a',('brink','side'):'side_walk_bm',('maggie','side'):'side_walk_bm'}
for s in ('front','slant','back','behind'): WALK['low',s]='low_walk4'; WALK['brink',s]='brink_walk4'; WALK['maggie',s]='mag_walk4'
def stand(p,s):
    c=clip('idle_%s3'%s,p,s); return c.D[0],c.x0,c.y0
def smooth(w): w=np.clip(w,0,1); return w*w*(3-2*w)
def still(c,b,S):
    "how far each drawing is from standing"
    return np.array([far(put(d,c.x0,c.y0,b),S) for d in c.D])
def ends(L,S,n,h,limit,length=.42,go=.36,late=.30):
    "from the moment a foot comes down (phase h) until he stands"
    m=int(round(n*length)); q=[L[int(round((h+u*go)*n))%n] for u in np.arange(m)/m]; return morph(q,[S]*m,smooth((np.arange(m)/m-late)/(1-late)),limit*2)
def begins(L,S,n,h,limit,length=.36,go=.30,early=.62):
    "from standing until the foot comes down that does so at phase h"
    m=int(round(n*length)); q=[L[int(round((h-go*(1-u))*n))%n] for u in np.arange(m)/m]; o=morph([S]*m,q,smooth(np.arange(m)/m/early),limit*2); o[0]=S; return o
def build(p,s,n=60,rate=1.5,fps=60,limit=1500,film=None):
    c=clip(film or WALK[p,s],p,s); S,x,y=stand(p,s); i=clip('idle_%s3'%s,p,s); b=box(c,i); S=put(S,x,y,b); E=beats(c); d=still(c,b,S); top=np.percentile(d,60)
    on=float(c.t[np.argmax(d>.10*top)]); on=max(0.,on-1.5); E=[e for e in E if e[0]>on+7.5]
    L,(t0,t1,t2)=loop(c,n,E[0][0]+5,limit=limit); L=[put(q,c.x0,c.y0,b) for q in L]
    first=E[0]; j=first[0]; f=0. if first[1]=='L' else .5; k=max(8,int(round((j-on)/24/rate*fps))); T=on+(j-on)*np.arange(k)/k; A=sample(c,T,limit,b); held=hold.count; A[0]=S; w=smooth((np.arange(k)/k-.55)/.45)
    back=[L[int(round((f-(1-u)*(j-on)/(t2-t0))*n))%n] for u in np.arange(k)/k]; A=morph(A,back,w,limit); A[0]=S
    print('%s %s: sets out %.1f-%.1f (%d drawings, foot %s, held %d)'%(p,s,on,j,k,first[1],held),flush=True)
    return dict(box=b,stand=S,loop=L,start=A,joins=f,begin=[begins(L,S,n,h,limit) for h in (0,.5)],stop=[ends(L,S,n,h,limit) for h in (0,.5)],t=(t0,t1,t2),on=on,first=first,clip=c)
def strip(q,m=11,k=.3,bg=(150,120,100)):
    from key import on as over
    I=np.linspace(0,len(q)-1,m).round().astype(int); return np.hstack([cv2.resize(over(q[i].astype(np.float32),bg).clip(0,255).astype(np.uint8)[...,::-1],None,fx=k,fy=k,interpolation=cv2.INTER_AREA) for i in I])
def save(R,name):
    W=max(o.shape[1] for o in R); cv2.imwrite(name,np.vstack([cv2.copyMakeBorder(o,0,0,0,W-o.shape[1],cv2.BORDER_CONSTANT) for o in R]))
if __name__=='__main__':
    O=[]
    for p,s in [a.split('_') for a in sys.argv[2:]]: r=build(p,s); O+=[np.hstack([strip(r['start'],9,.2),strip(r['begin'][0 if r['joins']>.2 else 1],7,.2)]),np.hstack([strip(r['stop'][0],8,.2),strip(r['stop'][1],8,.2)])]
    save(O,sys.argv[1])
