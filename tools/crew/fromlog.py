"fromlog.py f.log from to out.txt name : what the game told him between two moments, as a scene for the simulator"
import sys,re
log,a,b,out,name=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),sys.argv[4],sys.argv[5]; o=['S '+name]; last=None; t0=None
for l in open(log,errors='replace'):
    if not l.startswith('WALK '): continue
    q=l.split(); t=float(q[1])
    if t<a or t>b: continue
    t0=t if t0 is None else t0; x,y=float(q[3]),float(q[4]); gx,gy=float(q[9]),float(q[10]); goes=int(q[12]); facing=float(q[14]); o.append('W %.1f 0 %.2f %.2f %.1f %.1f %d 0 %.0f 1'%(t-t0,x,y,gx,gy,goes,facing)); end=t-t0
o.append('E %.0f'%end); open(out,'w').write('\n'.join(o)+'\n'); print(len(o),end)
