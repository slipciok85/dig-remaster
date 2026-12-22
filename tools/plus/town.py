# sketch of the evening town, 448x200 at two pixels each: street 150-186, Low is 67 high, doors 84 or more
import cairocffi as C,numpy as np,cv2,math,random
K=2.286; W,H=1024,456; s=C.ImageSurface(C.FORMAT_RGB24,W,H); c=C.Context(s); c.scale(W/448,H/200); random.seed(4)
def grad(x0,y0,x1,y1,*st):
    g=C.LinearGradient(x0,y0,x1,y1); [g.add_color_stop_rgb(o,*[v/255 for v in col]) for o,col in st]; return g
def poly(p,src,curve=False):
    c.move_to(*p[0])
    for q in p[1:]: c.curve_to(*q) if len(q)==6 else c.line_to(*q)
    c.close_path(); c.set_source(src) if not isinstance(src,tuple) else c.set_source_rgb(*[v/255 for v in src]); c.fill()
c.set_source(grad(0,0,0,125,(0,(38,26,74)),(.45,(98,52,120)),(.8,(214,104,70)),(1,(255,170,84)))); c.paint()
for i in range(26):   # long clouds
    y=20+i*3.6; x=random.uniform(-60,420); w=random.uniform(60,190); c.save(); c.translate(x,y); c.scale(w,random.uniform(1,2.6)); c.arc(0,0,1,0,7); c.restore(); c.set_source_rgba(*( (.30,.16,.42,.5) if i<16 else (.55,.22,.35,.5))); c.fill()
def tower(x,w,top,base,col,lit=0):
    poly([(x-w*.55,base),(x-w*.35,base-(base-top)*.4,x-w*.62,base-(base-top)*.62,x-w*.22,top+10),(x-w*.1,top+4,x,top-6,x,top-6),(x,top-6,x+w*.1,top+4,x+w*.22,top+10),(x+w*.62,base-(base-top)*.62,x+w*.35,base-(base-top)*.4,x+w*.55,base)],col)
    for i in range(lit):
        a=x+random.uniform(-.25,.25)*w; b=base-(base-top)*random.uniform(.15,.75); c.save(); c.translate(a,b); c.scale(1.1,1.9); c.arc(0,0,1,0,7); c.restore(); c.set_source_rgb(1,.78,.36); c.fill()
for x in range(0,460,21): tower(x+random.uniform(-6,6),random.uniform(12,22),random.uniform(58,88),124,(116,62,112),1)
for x,t in((60,44),(118,62),(196,34),(228,56),(262,24),(300,50),(344,40),(402,58)): tower(x,random.uniform(20,30),t,126,(74,40,88),5)
# canal
c.rectangle(0,122,448,30); c.set_source(grad(0,122,0,152,(0,(232,136,84)),(.5,(120,62,110)),(1,(48,30,74)))); c.fill()
for x,t in((60,44),(196,34),(262,24),(344,40)): c.rectangle(x-8,124,16,24); c.set_source_rgba(.22,.12,.28,.6); c.fill()
for i in range(70): x=random.uniform(0,448); y=random.uniform(125,149); c.rectangle(x,y,random.uniform(5,22),.7); c.set_source_rgba(1,.7,.4,.35); c.fill()
# bridge over the canal in the middle
B=(92,56,72)
poly([(150,152),(150,118),(176,96,250,96,276,118),(276,152),(262,152),(258,122,168,122,164,152)],B); c.move_to(150,117); c.curve_to(176,95,250,95,276,117); c.set_line_width(3); c.set_source_rgb(.62,.38,.36); c.stroke()
# street
c.rectangle(0,150,448,50); c.set_source(grad(0,150,0,200,(0,(150,92,74)),(.5,(104,62,62)),(1,(40,26,40)))); c.fill()
c.rectangle(0,148,448,4); c.set_source_rgb(.66,.42,.34); c.fill()
for y in (157,165,175,187):
    for x in range(-10,460,int(14+(y-150)*.7)): c.move_to(x+(y%7)*2,y); c.line_to(x+(y%7)*2+9+(y-150)*.4,y+.5); c.set_line_width(.8); c.set_source_rgba(.2,.12,.16,.7); c.stroke()
# the house of Ilo's mother on the left: round, organic, an open door with light, 88 high
def house(x0,x1,top,flip=False):
    m=(x0+x1)/2; poly([(x0,158),(x0-4,90,x0+4,top+20,m-10,top),(m+30,top-12,x1-2,top+40,x1,100),(x1+5,130,x1+3,150,x1+8,158)],grad(x0,0,x1,0,(0,(58,34,56)),(1,(128,74,66))) if not flip else grad(x0,0,x1,0,(0,(128,74,66)),(1,(52,30,54))))
    for i in range(7):
        t=i/6; a=x0+(x1-x0)*t; c.move_to(a,158); c.curve_to(a+6,120,a-8,80,m+(a-m)*.35,top+8); c.set_line_width(2.6); c.set_source_rgba(.20,.11,.18,.55); c.stroke()
def door(x,w,h,base=157,light=True):
    c.move_to(x-w/2,base); c.line_to(x-w*.62,base-h*.6); c.line_to(x,base-h); c.line_to(x+w*.62,base-h*.6); c.line_to(x+w/2,base); c.close_path(); c.set_source(grad(0,base-h,0,base,(0,(255,214,120)),(1,(240,140,60))) if light else grad(0,base-h,0,base,(0,(24,14,30)),(1,(50,28,44)))); c.fill_preserve(); c.set_line_width(3.4); c.set_source_rgb(.36,.21,.22); c.stroke()
house(-24,112,8); door(66,36,84); 
c.rectangle(52,134,28,3); c.set_source_rgb(.35,.17,.12); c.fill(); c.rectangle(55,137,2,16); c.rectangle(75,137,2,16); c.fill()
for x,y in((20,60),(92,52),(38,46)): c.save(); c.translate(x,y); c.scale(5,8); c.arc(0,0,1,0,7); c.restore(); c.set_source_rgb(1,.76,.36); c.fill()
# the gate on the right
house(336,470,2,True); door(392,46,104,157,False)
for x,y in((352,54),(438,60),(430,96)): c.save(); c.translate(x,y); c.scale(4.5,7); c.arc(0,0,1,0,7); c.restore(); c.set_source_rgb(1,.72,.34); c.fill()
# street lamps
for x in (132,214,300,):
    y=156; c.move_to(x,y); c.curve_to(x-3,y-40,x+2,y-60,x+3,y-78); c.set_line_width(2.6); c.set_source_rgb(.17,.10,.16); c.stroke(); g=C.RadialGradient(x+3,y-82,0,x+3,y-82,26); g.add_color_stop_rgba(0,1,.85,.5,.75); g.add_color_stop_rgba(1,1,.7,.3,0); c.set_source(g); c.arc(x+3,y-82,26,0,7); c.fill(); c.save(); c.translate(x+3,y-82); c.scale(4,6); c.arc(0,0,1,0,7); c.restore(); c.set_source_rgb(1,.93,.66); c.fill()
# rocks in front
poly([(0,200),(0,176),(18,170,30,182,46,184),(60,190,84,188,110,200)],(12,8,16)); poly([(448,200),(448,172),(430,170,418,184,398,185),(380,192,360,190,340,200)],(12,8,16))
a=np.ndarray((H,W,4),np.uint8,s.get_data())[...,:3].copy(); n=cv2.GaussianBlur(np.random.RandomState(1).randn(H,W).astype(np.float32),(0,0),1.6)*16+cv2.GaussianBlur(np.random.RandomState(2).randn(H,W).astype(np.float32),(0,0),7)*60
a=np.clip(a.astype(np.float32)*(1+n[...,None]/110),0,255).astype(np.uint8); cv2.imwrite('town_sketch.png',a)
t=cv2.resize(a,(448,200),interpolation=cv2.INTER_AREA); L=cv2.imread('/tmp/low.png'); L=cv2.resize(L,(L.shape[1]//8,L.shape[0]//8),interpolation=0); M=(L<250).any(2)
for x,y in((95,176),(240,172),(350,176)): h,w=M.shape; r=t[y-h:y,x:x+w]; r[M]=L[M]
cv2.imwrite('/tmp/t.png',cv2.resize(t,None,fx=3,fy=3,interpolation=0))
