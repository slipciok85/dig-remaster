"""everything somebody does with his feet that walks.py leaves out: runs in all directions, walk <-> run on the way, corners and going back while running, turning on the spot. python3 runs.py out.txt"""
import sys,math
sys.argv=[sys.argv[0],sys.argv[1]]; o=[]
ang=lambda a,b:math.degrees(math.atan2(-(b[0]-a[0]),(b[1]-a[1])*3))
def way(name,p,pts,face0,face1,runs=None,wait=(1000,1500)):
    "runs: for each stretch whether he runs on it"
    runs=runs or [1]*(len(pts)-1); o.append('S '+name); t=0; x,y=pts[0]
    put=lambda t,x,y,gx,gy,goes,f,r,n=None:o.append('W %.1f %d %d %d %.1f %.1f %d %d %.0f 1 %.1f %.1f'%((t,p,int(x),int(y),gx,gy,goes,r if goes else 0,f)+tuple(n or (gx,gy))))
    put(0,x,y,x,y,0,face0,0); t=wait[0]; gx,gy=pts[-1] # what is said about a moment holds until the next one: he is on his way from here to there
    for a,b,r in zip(pts,pts[1:],runs):
        v=18. if r else 6.; dx,dy=b[0]-a[0],b[1]-a[1]; n=max(1,int(math.ceil(max(abs(dx)/v,abs(dy)/(v/3.))))); f=round(ang(a,b)/45)*45; f=round(ang(a,b)/90)*90 if abs(dx)>abs(dy)*3 else f
        
        for i in range(n): put(t,a[0]+dx*i/n,a[1]+dy*i/n,gx,gy,1,f,r,b); t+=250/3.
    put(t,gx,gy,gx,gy,0,face1,0); o.append('E %.0f'%(t+wait[1]))
def spot(name,p,faces,each=900):
    o.append('S '+name); t=0
    for f in faces: o.append('W %.1f %d 100 150 100 150 0 0 %.0f 1'%(t,p,f)); t+=each; o.append('W %.1f %d 100 150 100 150 0 0 %.0f 1'%(t-50,p,f))
    o.append('E %d'%(t+800))
S=(100,150)
for p in range(3):
    for k,(dx,dy,f) in enumerate(((130,0,-90),(-130,0,90),(110,30,-45),(-110,30,45),(110,-30,-135),(-110,-30,135),(0,48,0),(0,-48,180),(40,0,-90),(-24,0,90),(0,16,0),(20,-12,-135))): way('r%d_%d'%(p,k),p,[S,(100+dx,150+dy)],f,f)
    for k,(dx,dy,f) in enumerate(((70,0,-90),(-70,0,90),(60,17,-45),(-60,17,45),(60,-17,-135),(-60,-17,135),(0,28,0),(0,-28,180))):
        a=(100+dx,150+dy); b=(100+2*dx,150+2*dy); way('wr%d_%d'%(p,k),p,[S,a,b],f,f,[0,1]); way('rw%d_%d'%(p,k),p,[S,a,b],f,f,[1,0])
    way('rb%d_0'%p,p,[S,(170,150),(230,168),(300,166)],-90,-90); way('rb%d_1'%p,p,[S,(170,150),(230,132),(230,110)],-90,180); way('rb%d_2'%p,p,[S,(180,150),(110,152)],-90,90); way('rb%d_3'%p,p,[S,(180,150),(110,152)],-90,90,[0,0]); way('rb%d_4'%p,p,[S,(100,170),(150,170)],0,-90)
    way('rb%d_5'%p,p,[S,(150,150),(190,162),(190,180)],-90,0,[0,0,0]); way('rb%d_6'%p,p,[S,(100,130),(150,120)],180,-90,[0,0])
    for a,b in ((0,180),(0,-90),(0,90),(-90,90),(-45,45),(-45,135),(90,-135),(180,45)): spot('t%d_%d_%d'%(p,a,b),p,(a,b,a))
open(sys.argv[1],'w').write('\n'.join(o)+'\n'); print(sum(l[0]=='S' for l in o),'ways')
