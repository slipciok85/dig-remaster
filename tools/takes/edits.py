"""scenes that seq.py cannot find by itself, by hand: which drawing in which picture (numbers of the pictures as they are played, see seq.py sheet)"""
def run(a,b,clip,n,z,m=False):
    "pictures a to b: drawings n to z of a movement"
    return {i:(clip,int(round(n+(z-n)*(i-a)/max(1,b-a))),m) for i in range(a,b+1)}
def hold(a,b,clip,n,m=False): return {i:(clip,n,m) for i in range(a,b+1)}
def stop(a,b): return {i:None for i in range(a,b+1)}
FIX={}  # (scene, person) -> {picture: (movement, number, mirrored) or None: he is not drawn}
OLD={}  # (scene, person) -> pictures in which he stays as he has been until now
NOT={}  # (scene, person) -> movements that do not belong there
BARE={33,34,204,262,263,164} # there is nothing but people in these
WHOLE={53,126,170,204,306,307,309,310,312} # there is no edge in these that cuts somebody's feet off
GRIP={} # pictures in which he has a pole in his hands: the one in front is on it
SPOT={306:(170.5,138.5),307:(49,18),309:(-44,16),310:(-44,16),312:(-44,16)} # he stays on one spot in these, whatever he does there: just where he has walked to
LINE=set() # the rock that the older poses stand behind is right there
INSTEAD={(57,0xd0767dad):[(35,-19.2,-64.2,1.,1,0)],(103,0x9f16a831):[(35,-131.2,-6.2,1.,1,0)]} # pictures of a single person: he turned his back there, for a tenth of a second
EVEN={100:.94} # scene -> the size of whoever is in it
SIZE={(171,'low'):[(0,.82),(9,.82),(10,.72),(13,.58),(14,.55),(17,.50),(20,.45),(25,.36),(31,.30),(31.5,.82),(32,.82)],(170,'low'):[(0,.82),(4,.82),(9,.75),(36,.75),(40,.70)],(126,'brink'):[(0,1.)],(126,'low'):[(0,1.)],(204,'low'):[(0,1.)]} # (scene, person) -> [(picture, how large he is)], what lies between is on the way from one to the next
HOLE={}  # (scene, person) -> pictures in which nothing of him is seen beside and below what the game shows of him
SUNK={} # (scene, person) -> {picture: (older picture, dx, dy, surface)}: as there, but farther on, and nothing of him is seen below the water
FRONT={} # (scene, person) -> pictures in which he goes by before all the others
NOBODY=set() # (scene, person): he is not in it at all, whatever colours there are: they belong to water, light or a creature
GONE={}  # (scene, picture) -> what is not to be seen any more of what is no person there: None for all of it, or a function of colours and places
KEEP={}  # (scene, picture) -> what is no person there after all: function of colours and places
EDGE={}  # (scene, person) -> ({pictures}, left, right): a wall that he comes out from behind, seen only between these columns
QUICK=set() # (scene, person): from one movement to another one of these he goes at once, or he would stand up in between
PAINT={} # name -> function(paintings, ...) that paints something new for ALSO: there its number is (name, ...)
ALSO={}  # (scene, picture) -> older paintings that stay there, before everybody else: (number, x, y, size)
ONLY={} # scene -> pictures that change at all; the others stay as they are
# Low and Maggie jump down to where Brink lies
def at(d,*where):
    "the same, but he stands where he does in that picture; or goes from one place to another one: at(d,first,last)"
    I=sorted(d); r={}
    for j,i in enumerate(I): q=d[i]; r[i]=None if q is None else q[:3]+((where[0],where[-1],j/max(1,len(I)-1)) if len(where)>1 else (where[0],where[0],0),)
    return r
def there(d,L,*how):
    "the same drawings, but he stands just here"
    return {i:d[i][:3]+L[i]+how for i in L}
_u={'by':'legs','above':True} # the edge of the ceiling hides the rest
FIX[58,'low']={0:None,**{i:v+(_u,) for i,v in run(6,12,'side8.0',8,9).items()},1:('side8.0',8,False),**run(2,5,'side8.0',8,8),**run(13,16,'side8.0',9,10),17:('side8.0',10,False,(16,18,.5)),**run(18,25,'side8.0',10,11),26:('side8.0',12,False),27:('side8.0',13,False),28:('side8.0',14,False),29:('side8.0',15,False),**run(30,34,'side8.0',16,20),35:('side8.0',21,False),36:('side8.0',22,False,(35,35,0)),37:('side1.1',14,False,(35,35,0)),
 **at(run(38,58,'slant2.2',18,28),38),**at(run(59,69,'slant2.2',29,51),38,70)}
OLD[58,'low']=range(70,200); OLD[58,'brink']=range(0,200)
FIX[58,'maggie']={**{i:v+({'by':'legs' if i>28 else 'feet','above':True},) for i,v in run(26,34,'slant3.1',8,10,True).items()},35:('slant3.1',10,True),36:('slant3.1',10,True),**run(37,48,'slant3.1',10,12,True),**run(49,52,'slant3.1',12,13,True),53:('slant3.1',14,True,(52,55,.33)),54:('slant3.1',14,True,(52,55,.67))}
OLD[58,'maggie']=range(55,200)
# the talk beside the wreck: Low has a hand on his hip, points about and steps nearer, Brink looks up to the sky
S='idle_slant'
FIX[33,'low']={**at({0:(S,0,True),**run(1,3,'slant4.2',6,14,True),**hold(4,14,'slant4.2',14,True),**run(15,17,'slant4.2',11,4,True),18:(S,0,True)},0),**at({**run(19,23,'slant4.2',28,40,True),**run(24,28,'slant4.2',42,49,True)},0,30),**at(hold(29,39,S,0,True),30)}
FIX[33,'brink']={**at({**hold(0,8,S,0,True),**run(9,12,'slant2.1',5,15,True),**hold(13,24,'slant2.1',15,True),**run(25,30,'slant2.1',14,4,True),**hold(31,39,S,0,True)},0)}
FIX[33,'maggie']=at(hold(0,39,S,0,True),1)
# out of the hole: he lies on its edge, pushes himself up and kneels, turns round, and pulls the others out one by one
FIX[34,'low']={**hold(0,2,'side9.1',44),**run(3,5,'side9.1',42,34),**run(6,9,'side9.1',30,24),**run(10,12,'side9.1',22,18),**run(13,18,'side9.1',17,12),**run(19,22,'side9.0',10,11,True),**run(23,27,'side9.0',11,9,True),**hold(28,34,'side9.0',9,True),35:('side9.0',11,True),
 **hold(36,38,'side9.0',12,True),**run(39,44,'side10.1',13,7,True),**run(45,52,'side10.1',6,1,True)}
HOLE[34,'low']=range(0,12)
# the boulder goes down
FIX[124,'low']={**hold(0,2,S,0),3:('slant3.1',5,False),4:('slant3.1',8,False),5:('slant3.1',11,False),**run(6,13,'slant3.1',14,39),14:('slant3.1',43,False),15:('slant3.1',48,False),**hold(16,23,S,0)}
FIX[124,'brink']=stop(0,23); FIX[124,'maggie']=stop(0,23)
# Maggie runs and jumps, Low comes too late
FIX[204,'maggie']={**hold(0,15,'walk_slant',12,True),16:('slant3.1',8,False),17:('slant3.1',10,False),18:('slant3.1',11,False),19:('slant3.1',12,False),20:('slant3.1',13,False),**run(21,25,'slant3.1',14,16),**stop(26,61),62:('walk_front',12,False)}
FIX[204,'low']={**hold(7,33,'walk_slant',12,True),7:('walk_slant',12,True,143.5,78.),8:('walk_slant',12,True,147.5,77.6),9:('walk_slant',12,True,150.6,77.3),10:('walk_slant',12,True,152.6,77.),11:('walk_slant',12,True,154.2,76.8),12:('walk_slant',12,True,155.4,76.7),**hold(34,42,S,0,True),**run(43,46,'slant14.2',6,14,True),**run(47,57,'slant14.2',18,60,True),**run(58,60,'slant14.2',68,77,True),61:(S,0,True)}
EDGE[204,'low']=(range(7,16),None,999)
# the long pole: he takes it, walks with it, lays it down, takes the other end and works with it
# He pulls the pole out in three heaves and springs back with each of them, lays it down, takes its end and carries it to the wheel. In the film he really has one in his hands, see pole.py;
# where it lies in the game follows from where his hands are, see remaster_pole.cpp
def way(P):
    "picture -> place, and between them on the shortest way: P is picture: (x,y)"
    I=sorted(P); r={}
    for i0,i1 in zip(I,I[1:]):
        for i in range(i0,i1+1): t=(i-i0)/(i1-i0); r[i]=(P[i0][0]*(1-t)+P[i1][0]*t,P[i0][1]*(1-t)+P[i1][1]*t)
    return r
def steps(P,clip,m=False):
    "picture -> number of the drawing, and between them evenly"
    I=sorted(P); r={}
    for i0,i1 in zip(I,I[1:]):
        for i in range(i0,i1+1): r[i]=(clip,int(round(P[i0]+(P[i1]-P[i0])*(i-i0)/(i1-i0))),m)
    return r
_a=way({12:(1.,-1.5),13:(6.,-4.),14:(12.,-6.5),15:(16.,-7.),16:(18.,-6.),34:(18.,-6.),35:(23.,-10.5),36:(28.,-13.5),37:(31.,-13.),47:(31.,-13.),48:(36.,-16.5),49:(41.,-17.5),50:(44.,-16.),118:(44.,-16.)})
_b=way({146:(-9.,-34.),154:(-34.,-34.),252:(-34.,-34.)})
FIX[178,'low']={**hold(0,2,S,0),**run(3,11,'slant12.2',2,10),
 **there(steps({12:0,16:6,26:18,32:36,33:36,37:25,45:15,48:28,55:37,63:46,83:61},'shovel18.0'),{i:_a[i] for i in range(12,84)}),
 **there(steps({84:3,93:29,102:43,107:62,115:98},'shovel18.1'),{i:_a[i] for i in range(84,116)}),**there(hold(116,118,S,0),{i:_a[i] for i in range(116,119)}),
 **hold(119,134,'walk_back',12,True),**hold(135,145,'walk_side',12),**there(hold(146,154,'walk_side',12),{i:_b[i] for i in range(146,155)}),
 **there({**hold(155,157,S,0),**steps({158:0,162:5,166:12,173:27,176:33,184:50},'shovel18.2',True),**steps({185:50,190:60,193:61,198:50,200:49},'shovel18.2',True),**steps({201:33,204:12,206:4,207:1},'shovel18.2',True),**hold(208,209,S,0),
  **steps({210:61,216:58,221:61},'shovel18.2',True),**steps({222:14,226:20,234:29,241:22,244:20},'slant12.2'),**run(245,248,'slant12.2',44,50),**hold(249,252,S,0)},{i:_b[i] for i in range(155,253)})}
# where the ground lights up: Low covers his eyes, crouches, comes nearer; Maggie holds on to Brink
FIX[53,'low']={0:('idle_back',0,False),1:('back5.1',2,False),2:('back5.1',47,False),3:('back5.1',45,False),**run(4,31,'back5.1',42,28),**run(32,36,'back5.1',44,51),**run(37,43,'back11.1',20,31),**run(44,54,'back11.1',34,47),**run(55,57,'side8.2',3,7,True),**run(58,63,'side8.2',9,30,True),64:('side8.2',44,True),65:('side8.2',46,True),**hold(66,78,S,0,True),79:('slant12.1',9,True),**run(80,92,'slant12.1',13,42,True),93:('slant12.1',49,True),**hold(94,150,S,0,True)}
FIX[53,'brink']={0:(S,0,True),1:('slant2.1',5,True),**run(2,11,'slant2.1',9,19,True),12:('slant2.1',25,True),**run(13,16,'slant2.1',52,55,True),**hold(17,21,S,0,True),22:('slant2.2',2,True),23:('slant2.2',3,True),24:('slant2.2',3,True),25:('slant2.2',2,True),26:('slant2.2',1,True),**hold(27,106,S,0,True),**run(107,110,'slant6.1',5,9,True),**run(111,113,'slant6.1',44,48,True),**hold(114,137,S,0,True),138:('slant6.1',6,True),**run(139,146,'slant6.1',11,30,True),**run(147,149,'slant6.1',43,49,True),150:(S,0,True)}
FIX[53,'maggie']={**hold(0,13,S,0,True),**run(14,18,'slant6.1',6,14,True),**run(19,24,'slant6.1',15,40,True),**run(25,29,'slant6.1',47,53,True),**hold(30,150,S,0,True)}
# he kicks the plant over the edge
FIX[201,'low']={**hold(0,2,S,0,True),3:('side10.0',1,True),**run(4,13,'side10.0',3,11,True),14:('side10.0',12,True,{'by':'head'}),15:('side10.0',18,True),16:('side10.0',22,True),17:('side10.0',44,True),18:('side10.0',46,True),19:('side10.0',49,True),**hold(20,30,S,0,True)}
# he runs after her, leans over the edge and looks down
FIX[203,'low']={**hold(0,9,'walk_side',12,True),10:('front7.0',3,False),11:('front7.0',6,False),**run(12,21,'front7.0',9,11),**run(22,28,'front7.0',9,3),29:('walk_side',12,True)}
HOLE[203,'low']=range(10,29)
# the end: they go into the gate one after the other
def plane(b): return {'rim':(lambda x,b=b:155+5.7*(x-b))} # what lies left of it is through already: it leans like the gate
def through(clip,L,m=False): return {i:(clip,n,m,x,y)+((plane(b),) if b else ()) for i,(n,x,y,b) in L.items()}
FIX[213,'low']={0:('idle_back',0,True),**hold(1,41,'idle_side',0),42:('idle_back',0,True)}
FIX[213,'brink']={**hold(0,1,'idle_behind',0),2:('walk_side',12,False),**run(3,9,'slant17.2',54,49),**through('slant17.2',{10:(48,126,188,None),11:(47,123,189,108),12:(47,120,190,113),13:(46,118,190,118)}),14:None,**stop(15,41),42:('idle_behind',0,False)}
FIX[213,'maggie']={**hold(0,2,'idle_behind',0),**hold(3,13,'walk_back',12,True),**hold(14,28,'walk_side',12),**through('walk_side',{29:(12,91,187,79),30:(12,87,187,85),31:(12,83,187,91)}),**stop(32,41),42:('idle_behind',0,False)}
FIX[214,'low']={0:('idle_back',0,True),36:('back11.0',41,False),37:('back11.0',39,False),38:('back11.0',37,False),39:('back11.0',35,False),**run(40,50,'back11.0',33,30),51:('back11.0',34,False),52:('back11.0',36,False),53:('back11.0',38,False),54:('back11.0',40,False),**hold(55,57,'idle_back',0),**hold(58,70,'walk_side',12),**through('walk_side',{71:(12,91,185,80),72:(12,87,185,86),73:(12,83,185,91)}),**stop(74,85),86:('idle_back',0,True)}
FIX[214,'brink']=stop(0,86); FIX[214,'maggie']=stop(0,86)
FIX[212,'brink']=stop(0,14); FIX[212,'maggie']=stop(0,14)
FIX[212,'low']={5:('slant2.1',27,False),6:('slant2.1',28,False),7:('slant2.1',30,False),8:('slant2.1',32,False),9:('slant2.1',40,False),10:('slant2.1',46,False),11:('slant2.1',48,False),**hold(12,14,S,0)}
# he puts something into the table before him
FIX[231,'low']={**run(0,6,'front7.0',1,9),**run(7,14,'front7.0',11,20),15:('front7.0',13,False),16:('front7.0',8,False),17:('front7.0',5,False),18:('front7.0',3,False),19:('front7.0',2,False),20:('front7.0',1,False)}
HOLE[231,'low']=range(0,21)
# both jump down, he climbs up and gives her a hand
FIX[262,'low']={**hold(0,1,S,0,True),**run(2,4,'side8.0',3,6,True),**run(5,9,'side8.0',8,12,True),10:('side8.0',14,True),11:('side8.0',30,True),12:('side8.0',33,True),**hold(13,22,S,0,True),**hold(23,25,'idle_back',0,True),**run(26,29,'behind6.0',7,20),**run(30,33,'behind6.1',11,33),**run(34,35,'back11.1',40,46),**hold(36,38,'idle_side',0,True),39:(S,0,True),40:('slant2.1',31,True),**run(41,47,'slant2.1',33,40,True),**run(48,52,'slant2.1',43,48,True),**hold(53,66,S,0,True)}
FIX[262,'maggie']={**hold(0,4,S,0,True),5:('slant3.1',5,True),6:('slant3.1',7,True),**run(7,10,'slant3.1',8,12,True),11:('slant3.1',14,True),12:('slant3.1',17,True),13:('slant3.1',46,True),14:('slant3.1',50,True),**hold(15,22,S,0,True),**hold(23,29,'idle_back',0,True),**hold(30,38,'idle_behind',0),39:('behind5.1',5,True),40:('behind5.1',8,True),**run(41,49,'behind5.1',10,34,True),50:('behind5.1',40,True),51:('behind5.1',47,True),52:('behind5.1',50,True),53:('behind5.1',53,True),**hold(54,57,'idle_behind',0),**hold(58,62,'walk_side',12,True),**hold(63,66,S,0,True)}
CLIMB=lambda a:{**hold(a,a+2,'idle_back',0,True),**run(a+3,a+6,'behind6.0',7,20),**run(a+7,a+10,'behind6.1',11,33),**run(a+11,a+12,'back11.1',40,46)}
FIX[164,'low']={**CLIMB(0),**hold(13,15,'idle_side',0,True),16:(S,0,True),17:('slant2.1',31,True),**run(18,24,'slant2.1',33,40,True),**run(25,29,'slant2.1',43,48,True),**hold(30,43,S,0,True),**CLIMB(44),**hold(57,58,'idle_side',0,True),**hold(59,60,S,0,True),61:('idle_back',0,True)}
FIX[164,'maggie']={**hold(0,6,'idle_back',0,True),**hold(7,15,'idle_behind',0),16:('behind5.1',5,True),17:('behind5.1',8,True),**run(18,26,'behind5.1',10,34,True),27:('behind5.1',40,True),28:('behind5.1',47,True),29:('behind5.1',50,True),30:('behind5.1',53,True),**hold(31,34,'idle_behind',0),**hold(35,39,'walk_side',12,True),**hold(40,43,S,0,True),**stop(44,61)}
FIX[263,'low']={**hold(0,1,S,0,True),**run(2,4,'side8.0',3,6,True),**run(5,9,'side8.0',8,12,True),10:('side8.0',14,True),11:('side8.0',30,True),12:('side8.0',33,True),**hold(13,15,S,0,True),**CLIMB(16),**hold(29,30,'idle_side',0,True),31:(S,0,True),32:('idle_back',0,True)}
FIX[263,'maggie']=stop(0,32)
# Brink on the narrow stone, and down in the shaft
FIX[305,'brink']={0:(S,0,True),**run(1,7,'slant2.2',46,42,True)}
_r='slant6.1' # the arm that he has left nothing of goes into the machine
FIX[306,'brink']={0:(S,0,True),1:(_r,3,True),2:(_r,5,True),3:(_r,6,True),4:(_r,8,True),5:(_r,10,True),6:(_r,13,True),7:(_r,15,True),8:(_r,17,True),9:(_r,19,True),10:(_r,21,True),11:(_r,23,True),12:(_r,25,True),13:(_r,28,True),14:(_r,31,True),15:(_r,43,True),16:(_r,45,True),17:(_r,47,True),18:(S,0,True),19:(_r,27,True),20:(_r,29,True),21:(_r,31,True),22:(_r,33,True),23:(_r,24,True),24:(_r,22,True),25:(_r,20,True),26:(_r,35,True)}
# the claws of the machine are in front of him, and he looks for something behind it: down to which line he is seen, from the spot of the actor
def claws(dx,dy,L=((-60,-13),(-5,-13),(-4,-16),(-3,-20),(-2,-25),(-1,-28),(0,-30),(1,-32),(2,-34),(2.9,-35),(3,-19),(4,-15),(5,-13),(8,-13.5),(11.9,-14),(12,-26),(13,-25),(16,-22),(19,-19),(20,-15),(21,-14),(22,-13),(90,-13))):
    import numpy as np
    U,V=zip(*L); return {'by':'head','rim':(lambda x,U=U,V=V:dy+float(np.interp(x-dx,U,V)))}
FIX[308,'brink']={i:v+(claws(0,0),) for i,v in {**run(0,3,'slant6.2',54,59),**hold(4,11,'slant6.2',60),12:('slant6.2',54,False)}.items()}; FIX[308,'brink'][13]=('slant6.2',54,False,claws(-19,15)) # 54 to 60: look.py, his hands are empty
FIX[313,'brink']={0:('slant6.2',4,False,claws(-20,11))}
# he kneels before the machine and works on it; now and then he is in it with his head
_w='slant1.0'
FIX[307,'brink']={i:(S,0,False) if n is None else (_w,n,False) for i,n in enumerate((None,3,5,8,10,12,13,15,16,18,20,22,24,26,28,29,30,27))}
FIX[309,'brink']={i:(S,0,True) if n is None else ('slant41.2',n,True) for i,n in enumerate((None,4,6,7,9,11,13,15,17,19,21,23,25,27,29,32,36,41,None))} # film 41: the hand that he still has does the work
_w='back5.2'
FIX[310,'brink']={i:(S,0,True) if n is None else (_w,n,False) for i,n in enumerate((None,3,6,9,12,14,15,16,18,20,22,24,26,28,30,24,21,17,15,17,19,18,15,6,None))}
FIX[312,'brink']={i:(S,0,True) if n is None else (_w,n,False) for i,n in enumerate((None,3,6,9,12,14,15,16,17,18,19,20,17,20,21,22,20,19,21,23,25,28,30,32,26,34,24,20,17,19,20,21,18,None))}
# they are not well
FIX[69,'brink']={**hold(0,5,'slant1.2',4,True),6:('slant1.2',2,True),7:('slant1.2',1,True),8:('slant2.1',3,True),**run(9,13,'slant2.1',7,20,True),14:('slant2.1',22,True),15:('slant2.1',24,True),16:('slant2.1',26,True),17:('slant2.1',28,True),18:('slant2.1',52,True),19:('slant2.1',55,True),20:(S,0,True),21:('slant1.2',4,True)}
FIX[70,'maggie']={0:('slant2.2',7,False),1:('slant2.2',6,False),2:('slant2.2',5,False),3:('slant2.2',3,False),**hold(4,8,S,0),9:('slant2.2',7,False)}
# he breaks the plate off the wall
FIX[72,'low']={**hold(0,12,'idle_back',0),13:('back11.0',6,False),14:('back11.0',10,False),15:('back11.0',11,False),16:('back11.0',12,False),17:('back11.0',13,False),**run(18,25,'back11.0',14,15),26:('back11.0',19,False),27:('back11.0',36,False),**run(28,33,'back11.1',39,41),**run(34,38,'back11.1',42,47),**hold(39,52,'idle_back',0)}
# the cave: Brink gets up and runs, and stands there again
# Brink gets hold of Low from behind and brings him down, strikes him, and turns to Maggie; he takes the crystals and runs. All that behind the edge of a rock
LINE={126}; RIM={'rim':71.5}
def spots(clip,L,m=True,more=RIM):
    "picture: number, x, y; what lies between is on the way from one to the next"
    r={}; I=sorted(L)
    for a,b in zip(I,I[1:]+I[-1:]):
        for i in range(a,max(b,a+1)): t=(i-a)/max(1,b-a); q=[u+(v-u)*t for u,v in zip(L[a],L[b])]; r[i]=(clip,int(round(q[0])),m,q[1],q[2])+((more,) if more else ())
    return r
OLD[126,'maggie']=[7,34,35]
FIX[126,'low']={**spots('side9.1',{4:(1,138,83),5:(3,143,85),6:(5,148,86),7:(8,152,83),8:(16,156,76),9:(24,161,85),10:(29,164,88),12:(30,165,88),14:(27,165,81),15:(28,165,82),16:(32,165,90),17:(33,165,96),70:(33,165,96),71:(33,160,89),73:(32,157,84),83:(28,151,82),84:(20,149,87),86:(14,149,85),88:(8,150,82),90:(3,156,83)}),
 **{i:q+(158,83,RIM) for i,q in {**hold(91,93,S,0,True),94:('slant4.1',20,True),95:('slant4.1',24,True),**run(96,115,'slant4.1',27,41,True),116:('slant4.1',44,True),117:('slant4.1',48,True),**hold(118,119,S,0,True)}.items()}}
FIX[126,'brink']={**spots('slant1.0',{1:(3,111,80),2:(5,113,81),3:(6,116,82),4:(7,120,82),5:(9,125,77),6:(9,132,76),7:(9,139,77),8:(10,146,80),9:(10,151,89),10:(9,152,87),11:(8,152,82),12:(6,152,84),13:(6,152,84),14:(8,153,82),15:(10,155,87),16:(11,158,88),18:(12,160,89),20:(13,160,86),22:(14,159,81),35:(25,159,81),38:(24,160,86),48:(16,160,89),50:(14,160,86),52:(26,160,84),54:(32,158,84),56:(35,156,86),57:(37,151,86),58:(41,145,87)}),
 0:(S,0,True,111,79,RIM),**{i:q+(RIM,) for i,q in {**hold(59,61,'run_side',12),**hold(62,64,'run_back',12,True)}.items()},**stop(65,119),**{i:(S,0,True,111,79,RIM) for i in range(120,126)}}
FIX[126,'maggie']=spots('slant4.1',{8:(6,216,80),11:(14,218,80),15:(24,219,79),16:(34,218,80),19:(42,214,81),22:(47,214,81),26:(38,218,79),33:(28,219,79)},False,None)
def turn(d,a,z):
    "the same, turned around his hips: from so many degrees to so many"
    I=sorted(d); return {i:d[i]+({'spin':int(round(a+(z-a)*j/max(1,len(I)-1)))},) for j,i in enumerate(I)}
def by(d,what,**more): return {i:q+(dict(by=what,**more),) for i,q in d.items()}
# he dives
START={0:('idle_back',0,False),**by({1:('idle_side',0,True),2:('side9.2',4,True),**run(3,7,'side9.2',7,14,True),8:('side9.2',17,True),9:('side9.2',20,True)},'feet')}
FIX[171,'low']={**START,10:('side9.2',23,True),11:('side9.2',24,True),12:('side9.2',26,True),13:('side9.2',28,True),**run(14,16,'side9.2',30,33,True),17:('side9.2',35,True),**turn(hold(18,21,'side9.2',36,True),15,50),**turn(hold(22,31,'side9.2',36,True),56,72),32:('idle_back',0,False)}
FIX[170,'low']={**START,10:('side9.2',23,True),11:('side9.2',24,True),12:('side9.2',26,True),13:('side9.2',28,True),**run(14,24,'side9.2',29,33,True),25:('side9.1',40,True),26:('side9.1',28,True),27:('side9.1',24,True),28:('side9.1',21,True),29:('side9.1',19,True),30:('side9.1',18,True),31:('side9.1',17,True),32:('side9.1',16,True),33:('side9.1',14,True),34:('side9.1',13,True),**run(35,38,'side9.1',12,9,True),39:('side9.1',8,True),40:('side9.1',6,True),41:('side9.1',4,True),**hold(42,43,S,0)}
# he works on the wall
FIX[94,'low']={**run(1,18,'back5.0',5,38),**run(22,40,'back5.0',5,38)}; OLD[94,'low']=range(0,61)
# the rope comes down
FIX[50,'low']={26:('back11.1',31,True),27:('back11.1',34,True),28:('back11.1',37,True),29:('back11.1',40,True),30:('back11.1',44,True)}; OLD[50,'low']=range(0,45)
# he lets the rope down, winds it up, kneels, and gives it away
FIX[71,'brink']=stop(0,122); FIX[71,'maggie']=stop(0,122)
FIX[71,'low']={**hold(0,5,'slant12.1',13,True),**run(6,11,'slant12.1',14,42,True),**run(12,32,'slant2.0',24,46,True),**run(33,37,'slant12.1',13,30,True),38:('slant2.1',10,True),**run(39,51,'slant2.1',13,24,True),52:('slant2.1',28,True),53:('slant2.1',32,True),54:('slant2.1',36,True),**stop(55,72),
 73:('slant2.1',36,True),74:('slant2.1',8,True),**run(75,81,'slant2.1',13,24,True),82:('slant2.1',28,True),**run(83,85,'slant2.1',34,38,True),**hold(86,94,S,0,True),**run(95,106,'slant2.1',35,43,True),**run(107,118,'slant12.1',13,46,True),119:('slant12.1',50,True),**hold(120,122,S,0,True)}
# the rest of the climb: Maggie steps behind him, and Brink comes out with his help, once with her there and once without
FIX[34,'low'].update({**hold(53,57,S,0,True),**hold(65,72,'side9.0',9,True),**run(73,79,'side9.0',9,10,True),80:('side9.0',6,True),**run(81,88,'side10.1',10,2,True),**hold(89,92,S,0,True),**hold(93,100,'side9.0',9,True),**run(101,107,'side9.0',9,10,True),108:('side9.0',6,True),**run(109,116,'side10.1',10,2,True),**hold(117,120,S,0,True)})
FIX[34,'maggie']={**hold(53,57,'idle_behind',0),**hold(80,92,'idle_front',0),**stop(93,126)}
OUT=lambda a:{a:('slant1.0',14,False),a+1:('slant1.0',16,False),a+2:('slant1.0',18,False),**run(a+3,a+6,'slant1.0',20,31),a+7:('slant1.0',34,False),a+8:('slant1.0',36,False),a+9:('slant1.0',38,False),a+10:('slant1.0',41,False)}
FIX[34,'brink']={**OUT(78),**hold(89,92,'idle_side',0),96:('back5.1',11,True),**hold(97,99,'back5.1',16,True),100:('back5.1',7,True),**hold(101,105,'slant3.1',11,True),**OUT(106),**hold(117,120,'idle_side',0)}
_l={58:('side9.0',3,True),59:('side9.0',4,True),60:('side9.0',5,True),61:('side9.0',5,True),62:('side9.0',6,True),63:('side9.0',7,True),64:('side9.0',8,True)}
FIX[34,'low'].update(there({**FIX[34,'low'],**_l,**hold(66,67,'side9.0',9,True)},{56:(50.,25.6),57:(50.6,25.6),58:(53.4,25.8),59:(56.6,26.3),60:(59.4,27.2),61:(62.,28.5),62:(65.,30.),63:(68.4,31.3),64:(71.4,32.6),65:(73.8,33.5),66:(76.,33.9),67:(77.6,34.)}))
_l={76:(65.6,33.7),77:(60.5,31.6),78:(58.5,29.4),79:(57.5,27.2),80:(55.,25.2),81:(44.4,24.),82:(42.3,23.2),83:(41.5,22.6),84:(41.5,22.4),85:(42.4,22.4),86:(43.,22.5),87:(43.8,22.7),88:(44.6,23.2),89:(44.4,23.7)}
FIX[34,'low'].update(there(FIX[34,'low'],{**_l,**{i+28:(x-8,y) for i,(x,y) in _l.items()}})) # the second time is the first one, a little to the left
_l={78:(103.5,46.1),79:(100.6,44.6),80:(99.2,42.6),81:(98.4,37.7),82:(96.6,31.6),83:(95.,27.9),84:(92.2,26.7),85:(89.1,26.5),86:(85.3,26.3),87:(79.8,25.9),88:(75.4,25.6),89:(75.2,25.5),90:(75.,25.5),91:(75.,25.5),92:(75.,25.5)}
FIX[34,'brink'].update(there(FIX[34,'brink'],{**_l,**{i+28:(x-8,y) for i,(x,y) in _l.items()}},{'seen':True}))
# ---- The films 19 to 24. Who pulls somebody up or out of a hole stands beside her as in the film: see pairs.py, the places were measured there
def go(d): return {i:q for i,q in d.items()}
def line(L):
    "picture -> place, and what lies between on the way"
    I=sorted(L); return {I[0]:L[I[0]],**{i:tuple(u+(v-u)*(i-a)/(b-a) for u,v in zip(L[a],L[b])) for a,b in zip(I,I[1:]) for i in range(a,b+1)}}
def along(a,b,clip,n,z,L,m=False,**how):
    "pictures a to b: drawings n to z, at the places L: {picture: (x, y)} or one place"
    P=line(L) if isinstance(L,dict) else {i:L for i in range(a,b+1)}; r=run(a,b,clip,n,z,m); return {i:q+tuple(P[min(max(i,min(P)),max(P))])+((how,) if how else ()) for i,q in r.items()}
def fixed(I,clip,n,x,y,m=False,**how): return {i:(clip,n,m,x,y)+((how,) if how else ()) for i in I}
# Out of the hole. He stays where he squats; the other one comes out 30 (Maggie) or 33 (Brink) pixels to the right of him, the drawing of her begins 15 later than his
_x,_y=64.,31.5
FIX[34,'low'].update({**along(19,22,'side9.0',10,11,{19:(66.,29.8),22:(66.5,31.)},True),**along(23,31,'side9.0',11,9,(66.5,31.),True),**along(32,55,'slant21.0',2,58,(_x,_y),True),**fixed((56,57),S,0,_x,_y,True),**along(58,65,'side9.0',3,9,(66.5,31.),True),
 **along(66,91,'slant21.1',2,60,(_x,_y),True),**fixed((92,),S,0,_x,_y,True),93:('side9.0',9,True,66.5,31.),**along(94,119,'slant21.1',2,60,(_x,_y),True),**fixed((120,),S,0,_x,_y,True)})
HOLE[34,'low']=range(0,12)
_n=lambda i,a,b:2+(58 if b-a==25 else 56)*(i-a)/(b-a)
FIX[34,'maggie']={**stop(0,126),**{i:('behind21.0',int(round(_n(i,32,55)-15)),False,_x+30.26,_y-.25,{'size':1.0251}) for i in range(32,56) if _n(i,32,55)>=15},
 **along(56,69,'walk_side',12,12,{56:(91.5,32.2),58:(83.,34.4),60:(74.,35.7),63:(60.5,36.),66:(46.5,35.7),68:(38.,35.3),69:(34.5,35.2)}),**fixed(range(70,93),'idle_behind',0,34.5,35.2,True)}
FIX[34,'brink']={**stop(0,126),**{i+j:('back21.0',int(round(_n(i,66,91)-15)),False,_x+33.02,_y-.17,{'size':.9952}) for i in range(66,92) for j in (0,28) if _n(i,66,91)>=15},**fixed((92,120),'idle_back',0,_x+33.02,_y-.17,False,size=.9952)}
# Up the ledge: the same pull twice, the second time a little further down and to the right
_up=[384]*21+[356,329,289,249,209,169,109,49,16]+[0]*14
for c_,o_,dx_,dy_ in ((164,0,0,0),(262,23,4,3)):
    lx,ly=109.5+dx_,134.8+dy_; num=lambda i:3+(i-18)*40/13.
    FIX[c_,'low'].update({13+o_:('idle_side',0,True,112.5+dx_,139.5+dy_),14+o_:('idle_side',0,True,110.5+dx_,136.6+dy_),**along(15+o_,17+o_,'slant2.1',2,11,(lx,ly),True),**{i+o_:('slant21.2',int(round(num(i))),True,lx,ly) for i in range(18,32)},**fixed(range(32+o_,44+o_),S,0,lx,ly,True)})
    FIX[c_,'maggie'].update({**fixed(range(0+o_,7+o_),'idle_back',0,141.2+dx_,177.+dy_,True),**fixed(range(7+o_,17+o_),'idle_behind',0,141.6+dx_,177.1+dy_),17+o_:('behind21.1',1,False,lx+33.1,ly-.2+_up[1]*.8926/8,{'size':1.0239}),
     **{i+o_:('behind21.1',int(round(num(i))),False,lx+33.1,ly-.2+_up[int(round(num(i)))]*.8926/8,{'size':1.0239}) for i in range(18,32)},32+o_:('idle_behind',0,False,lx+33.1,ly-.2),**along(33+o_,38+o_,'walk_side',12,12,{33+o_:(lx+35,ly+.4),38+o_:(162.+dx_,140.+dy_)},True),**fixed(range(39+o_,44+o_),S,0,166.+dx_,140.3+dy_,True)})
FIX[262,'low'][66]=(S,0,True,115.8,39.7)
# The jammed door: with the jaw bone, with the shovel, with his bare hands. The edge that he works on is at 56.5
OLD.pop((94,'low'))
_b,_s,_h=(40.,21.2),(44.,21.2),(41.,21.2)
_loop=lambda d,clip,at_:{i:(clip,n,False)+at_ for i,n in d.items()}
FIX[94,'low']={**fixed((0,19,20,21,41,58,59,60),'idle_back',0,41.,21.2),**_loop({1:3,2:6,3:9,4:10,5:12,6:14,7:17,8:20,9:36,10:39,11:42,12:40,13:35,14:22,15:18,16:13,17:9,18:4},'back19.1',_b),
 **_loop({22:4,23:5,24:6,25:7,26:8,27:9,28:13,29:18,30:26,31:22,32:19,33:24,34:27,35:28,36:18,37:11,38:8,39:6,40:4},'back24.0',_s),
 **_loop({42:7,43:13,44:37,45:33,46:30,47:27,48:25,49:27,50:29,51:31,52:33,53:36,54:34,55:35,56:41,57:46},'back20.1',_h)}
GONE.update({(94,i):None for i in range(0,41)})
# The cover in the big room: he pushes the narrow end of the jaw bone under it and levers it off
OLD.pop((72,'low'),None)
FIX[72,'low']={**fixed(range(0,13),'idle_back',0,-52.,9.9),**_loop({13:5,14:8,15:9,16:10,17:11,18:12,19:14,20:18,21:22,22:26,23:30,24:33,25:37,26:43,27:44,28:40,29:35,30:28,31:20,32:14,33:11,34:9,35:7,36:5,37:3,38:1},'back19.0',(-52.,9.9)),**fixed(range(39,53),'idle_back',0,-52.,9.9)}
GONE.update({(72,i):(lambda q,x,y:((q[...,2]>96)&(q[...,0]>168))|(x<-46)) for i in range(13,46)})
# Sparks: he covers his eyes, ducks, gets up, walks out of their way and looks back
OLD.pop((53,'low'),None)
FIX[53,'low']={0:('idle_back',0,True,27.,26.3),**_loop({},'',()),**along(1,8,'back19.2',3,15,(27.,26.3),True),**along(9,34,'back19.2',16,35,(27.,26.3),True),**along(35,41,'back19.2',36,45,(27.,26.3),True),**along(42,49,'back19.2',46,57,(27.,26.3),True),**along(50,61,'walk_side',12,12,{50:(24.,26.),54:(9.,24.6),58:(-5.,21.6),61:(-13.4,19.8)}),**fixed(range(62,67),S,0,-13.4,19.8,True)}
# They sink to where Brink lies. Low comes down behind his feet, turns to him and kneels; Maggie comes down at his head and stays there on her knees
OLD.pop((58,'low'),None)
FIX[58,'low']={0:None,1:None,**{i:q+({'above':True},) for i,q in along(2,25,'back20.0',8,29,{2:(178.,44.),4:(178.,56.),6:(178.,64.),9:(178.,70.),12:(178.5,77.),15:(180.,85.),18:(183.,93.),21:(188.,100.),25:(197.,109.)},True).items()},**along(26,30,'back20.0',30,38,{25:(197.,109.),28:(202.,120.),30:(206.,130.)},True),**along(31,35,'back20.0',39,49,(206.,130.),True),**fixed((36,37),S,0,206.,130.),
 **along(38,58,'slant2.2',13,28,(206.,130.)),**along(59,69,'slant2.2',29,51,{59:(206.,130.),69:(206.,130.)}),**fixed(range(70,73),S,0,206.,130.)}
# the stones that lie on Brink's legs, and the one that Low takes away and lays down
_glows=lambda q,x,y:(q[...,0]>96)&(q[...,0]>q[...,2]+56)&(q[...,1]<200)
KEEP.update({(58,i):(lambda q,x,y:_glows(q,x,y)&(x>179)&(y>114)) for i in range(0,73)})
OLD.pop((58,'maggie'),None)
FIX[58,'maggie']={**{i:q+({'above':True},) for i,q in along(26,37,'slant7.0',14,38,{26:(159.,45.),28:(158.,54.),30:(157.,63.),33:(156.,73.),37:(154.,84.)},True).items()},**along(38,55,'slant7.0',40,84,{37:(154.,84.),42:(150.,93.),46:(145.,101.),50:(139.,110.),53:(135.,117.),55:(134.,119.)},True),**along(56,60,'slant7.1',1,6,(134.,119.),True),**along(61,71,'slant7.1',8,28,(134.,119.),True),72:('slant7.1',30,True,134.,119.)}
# and there she stays, with his head between her hands, until she gets up; Low stands at his feet and looks down at him
FIX[60,'brink']=fixed(range(0,24),'slant3.1',40,173.,133.,True); FIX[60,'low']=stop(0,23)
FIX[60,'maggie']={**{i:('slant7.1',n,True,134.,119.) for i,n in {0:30,1:28,2:26,3:24,4:22,5:20,6:20,7:14,8:10,9:7,10:6,11:5,12:4,13:2,14:1}.items()},15:(S,0,True,134.,119.),**{i:('slant7.1',n,True,134.,119.) for i,n in zip(range(16,24),(17,18,19,20,21,20,19,18))}}
FIX[59,'maggie']=stop(0,25); FIX[59,'brink']=stop(0,25)
FIX[59,'low']={**{i:('slant2.1',n,False,206.,130.) for i,n in {**{j:5 for j in range(0,19)},19:4,20:3,21:1,24:5,25:5}.items()},**fixed((22,23),S,0,206.,130.)}
# He lets the cord down from the coil in his hand, winds it up and hangs it up: the coil is that of the game, his fist is where it hangs
FIX[71,'low'].update({**along(0,8,'slant23.0',46,57,(100.7,117.7),True),**fixed((9,10,11),S,0,100.7,117.7,True),**along(12,17,'slant23.0',44,28,(101.,118.),True),**along(18,23,'walk_slant',12,12,{18:(101.,119.5),23:(103.,129.5)},True),**along(24,36,'slant23.0',38,14,(103.,130.),True),37:('slant2.1',6,True,103.,131.),
 **along(82,85,'slant23.0',52,44,(100.7,117.7),True),**fixed(range(86,93),S,0,100.7,117.7,True),**along(93,98,'slant23.0',57,44,(99.5,117.7),True),**fixed(range(99,103),'slant23.0',44,99.5,117.7,True),**along(103,106,'slant23.0',43,36,(99.5,117.7),True),
 **along(107,109,'walk_side',12,12,{107:(103.5,117.),109:(114.5,115.8)},True),**along(110,113,'back24.1',3,12,(116.,115.6)),114:('back24.1',22,False,116.,115.6),**along(115,116,'back24.1',8,3,(116.,115.6)),**along(117,119,'walk_side',12,12,{117:(112.,116.),119:(103.,117.4)}),**fixed(range(120,123),S,0,100.8,116.9,True)})
# Maggie runs to the edge and jumps, Low runs after her and comes too late
_run=lambda d:{i:('run'+q[0][4:],)+q[1:] if q and q[0].startswith('walk') else q for i,q in d.items()}
FIX[204,'maggie']=_run(FIX[204,'maggie']); FIX[204,'low']=_run(FIX[204,'low'])
# The gate is a mirror that stands at a slant: whoever walks up to it is seen in it as well. (scene, person) -> ({picture: x, y}, down to which line of the picture it is seen).
# The turn is the engine's, see RemasterCrew::Role::glass. Measured against the pictures of 1995 with the outline of each of them, mirrored
def way(L):
    "from one picture to the next"
    I=sorted(L); return {i:tuple(u+(v-u)*(i-a)/(b-a) for u,v in zip(L[a],L[b])) for a,b in zip(I,I[1:]) for i in range(a,b+1)}
SILL=lambda x:196-.6*(x-80)
GLASS={(213,'brink'):(way({0:(117,205),2:(118,204),5:(121,211),13:(122,213)}),SILL,{11:110,12:105,13:100}),
 (213,'maggie'):(way({17:(91,218),18:(91,216),20:(89.5,214),22:(90,209.5),24:(91,203.5),26:(88.5,198.5),31:(87,196)}),SILL,{30:85,31:79}),
 (214,'low'):(way({60:(76,203),62:(75,201),64:(75,198.5),66:(74.5,193.5),68:(77,191),70:(82,188.5),73:(87,187)}),SILL,{72:86,73:80})}
import small # and the small movements outside of the scenes
# Low in his flying chair, see suittool.py: scene -> {picture: (film, number, mirrored, x, y, size)}. The wrench stays at the plate: when he pulls, the chair gives way
SUITS={}
def _turns(L,x,y,size,m=False): return {i:('act_lowsuit_slant49',int(round(d/4.5)),m,x,y,size) for i,d in L.items()}
_w=.74
SUITS[8]={**_turns({0:45,1:45,2:45,3:47,4:54},-3.,-1.,_w),**_turns({5:68},-2.6,-.9,_w),**_turns({6:86},-2.2,-.7,_w),**_turns({7:104},-1.7,-.5,_w),**_turns({8:120},-1.2,-.3,_w),**_turns({9:132,10:135},-.8,-.2,_w),
 **{i:('act_lowsuit_slant48.0',n,False,-.6+min(1.,(i-11)/7)*.6,-.1,_w) for i,n in {11:1,12:3,13:5,14:8,15:12,16:15,17:17,18:18,19:19,20:20,21:21,22:22,23:24,24:26,25:28}.items()},
 **{i:('act_lowsuit_slant48.1',n,False)+{12:(-3.,1.),13:(-3.,-2.6)}[n]+(_w,) for i,n in {26:12,27:12,28:13,29:13,30:13,31:13,32:12,33:12,34:12}.items()},
 **{i:('act_lowsuit_slant48.0',n,False,x,y,_w) for i,(n,x,y) in {35:(28,0.,0.),36:(23,0.,0.),37:(21,0.,0.),38:(20,0.,0.),39:(19,0.,0.),40:(18,0.,0.),41:(14,0.,0.),42:(8,0.,0.),43:(1,0.,0.)}.items()},**_turns({44:135},-.5,-.2,_w),**_turns({45:112},-1.8,-.6,_w),**_turns({46:76,47:45,48:45},-3.,-1.,_w)}
_b='act_lowsuit_behind48.2'
SUITS[1]={**{i:(_b,n,False,0.,0.,1.) for i,n in {4:26,5:20,6:15,7:10,8:14,9:17,10:19,11:21,12:23,13:26,14:30,15:30,32:24,33:20,34:17,35:14,36:8,37:0}.items()},**{i:(_b,int(round(60+(i-16)*1.9)),False,0.,0.,1.) for i in range(16,32)},
 43:('act_lowsuit_slant49',35,True,0.,0.,1.),44:('act_lowsuit_slant49',30,True,0.,0.,1.),**{i:('act_lowsuit_slant52.2',n,True,x,0.,1.) for i,(n,x) in {45:(23,0.),46:(26,0.),47:(28,0.),48:(33,0.),49:(42,-2.),50:(50,-6.),51:(57,-11.),52:(62,-15.),53:(66,-18.),54:(70,-20.),55:(74,-20.)}.items()}}
