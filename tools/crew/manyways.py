import sys,random,math
src=open('/home/claude/work/crew/walks.py').read().split("P0=(100,150)")[0]; sys.argv=['x','/tmp/manyways.txt']; exec(src)
random.seed(11)
for p in range(3):
    for k in range(40):
        a=random.uniform(0,2*math.pi); d=random.uniform(18,120); q=[(300,150),(300+d*math.cos(a),150+d*math.sin(a)/3)]
        if k%3==0: b=random.uniform(0,2*math.pi); e=random.uniform(18,90); q.append((q[1][0]+e*math.cos(b),q[1][1]+e*math.sin(b)/3))
        dx,dy=q[-1][0]-q[-2][0],q[-1][1]-q[-2][1]; f=round(ang(q[-2],q[-1])/45)*45 if False else None
        g=lambda a,b:math.degrees(math.atan2(-(b[0]-a[0]),(b[1]-a[1])*3)); f=g(q[-2],q[-1]); f=round(f/90)*90 if abs(dx)>abs(dy)*3 else round(f/45)*45; f=-f if False else f
        way('r%d_%d'%(p,k),p,q,random.choice((0,45,-45,90,-90,135,-135,180)),(f+180)%360-180)
open('/tmp/manyways.txt','w').write('\n'.join(o)+'\n'); print(sum(l[0]=='S' for l in o),'ways')
