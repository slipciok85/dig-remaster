"""walks as the game makes them: twelve times in a second it puts him somewhere else, six pixels or two lines further, and three times as far when he runs. python3 walks.py out.txt"""
import sys,math,random
random.seed(3); o=[]; TICK=250/3.
def way(name,person,pts,face0,face1,speed=6.,wait=(1200,1800),runs=0,nudge=(0,0)):
    "pts: corners of the way in pixels of the game; 6 across and 2 deep for each tick"
    o.append('S '+name); t=0; x,y=pts[0]; ang=lambda a,b:math.degrees(math.atan2(-(b[0]-a[0]),(b[1]-a[1])*3)); 
    def put(t,x,y,gx,gy,goes,f,n=None): o.append('W %.1f %d %d %d %.1f %.1f %d %d %.0f 1 %.1f %.1f'%((t,person,int(x),int(y),gx,gy,goes,runs if goes else 0,f)+tuple(n or (gx,gy)))) # the game counts whole pixels and lines
    put(0,x,y,x,y,0,face0); t=wait[0]; put(t,x,y,x,y,0,face0); gx,gy=pts[-1]
    for a,b in zip(pts,pts[1:]):
        dx,dy=b[0]-a[0],b[1]-a[1]; n=max(1,int(math.ceil(max(abs(dx)/speed,abs(dy)/(speed/3.))))); f=round(ang(a,b)/45)*45
        f=round(ang(a,b)/90)*90 if abs(dx)>abs(dy)*3 else f
        for i in range(1,n+1): t+=TICK; put(t,a[0]+dx*i/n,a[1]+dy*i/n,gx,gy,int(i<n or b is not pts[-1]),f,b)
    t+=TICK; put(t,gx+nudge[0],gy+nudge[1],gx,gy,0,face1); t+=wait[1]; o.append('E %.0f'%t)
P0=(100,150)
for p in range(3):
    for k,(dx,dy) in enumerate(((60,0),(-60,0),(50,16),(-50,16),(50,-16),(-50,-16),(0,24),(0,-24),(12,0),(-6,0),(3,2),(140,5))):
        way('w%d_%d'%(p,k),p,[P0,(P0[0]+dx,P0[1]+dy)],(0,90,-90,45,-45,135,-135,180)[k%8],(0,-45,45,90,-90,135)[k%6])
    way('w%d_bend'%p,p,[P0,(130,150),(150,162),(185,160)],-45,-45); way('w%d_nudge'%p,p,[P0,(140,152)],-45,45,nudge=(3,1.5)); way('w%d_run'%p,p,[P0,(220,154)],-45,-45,speed=18.,runs=1)
open(sys.argv[1],'w').write('\n'.join(o)+'\n'); print(sum(l[0]=='S' for l in o),'walks')
