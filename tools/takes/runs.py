"runs: the cycle of each"
import sys; sys.path.insert(0,'/home/claude/work/drawn')
from walks import *
RUN={s:'run_%s3'%s for s in ('front','slant','side','back','behind')}; EARLY=dict(front=34,slant=48,side=46,back=60,behind=60)
def build_run(p,s,n=40,limit=3200):
    c=clip(RUN[s],p,s); i=clip('idle_%s3'%s,p,s); b=box(c,i); L,t=loop(c,n,EARLY[s],limit=limit); return dict(box=b,loop=[put(q,c.x0,c.y0,b) for q in L],t=t,clip=c,held=hold.count)
if __name__=='__main__':
    O=[]
    for p,s in [a.split('_') for a in sys.argv[2:]]: O.append(strip(build_run(p,s)['loop']+[],14,.24))
    save(O,sys.argv[1])
