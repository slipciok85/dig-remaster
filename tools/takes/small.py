"""the small movements outside of the scenes: who takes something out, puts it away, digs, throws, hides. All of them come from films, what they hold in their hands was drawn there with them.
Numbers of the pictures as they are played, see /tmp/times.py; the places were measured from the boots of the game"""
from edits import FIX,OLD,GONE,KEEP,HOLE,EDGE,ONLY,QUICK,ALSO,PAINT,NOBODY,SUNK,line
S='idle_slant'
def nums(clip,P,at,m=False,**how):
    "picture -> number of the drawing; at: where he stands, one place or {picture: place}"
    L=line(at) if isinstance(at,dict) else None; return {i:(clip,int(n),m)+tuple(L[min(max(i,min(L)),max(L))] if L else at)+((how,) if how else ()) for i,n in P.items()}
def seq(a,*N): return {a+i:n for i,n in enumerate(N)}
def ramp(a,b,n,z): return {i:int(round(n+(z-n)*(i-a)/max(1,b-a))) for i in range(a,b+1)}
def gone(c,I,f=None): GONE.update({(c,i):f for i in I})
# He takes the crystal out of his pocket, squats and holds it low; it goes to pieces and runs down, and he gets up with empty hands
_c={**seq(0,0,2,4,6,8,9,10,12,13,14,16,18,20,22,25,27),**ramp(16,21,28,35),22:38,23:41,24:44,**ramp(25,33,45,47),34:49,35:54,36:59,37:63,38:66,39:69,40:70,41:71}
for c_,x_,y_ in ((57,2.8,.1),(103,-109.2,58.1)):
    FIX[c_,'low']=nums('slant30.3',_c,(x_,y_),True)
    gone(c_,range(0,23)); gone(c_,range(23,36),lambda q,x,y,y_=y_:y<y_-8)
# Maggie's hands while she talks
_m=(-1.3,.8)
FIX[47,'maggie']={**nums('slant8.2',{0:3,1:6,2:10,3:20,4:23,5:26,6:31,7:15,38:14,41:4,42:7,43:10,44:13,45:13},_m,True),**nums('slant6.2',{9:20,10:23,11:26,12:32,13:32,63:32,64:43,65:46,66:48},_m,True),
 **nums('slant8.1',seq(15,5,11,13,15,17,20,23,27,31,35,39,43,47,50,52,55,57),_m,True),**nums('slant1.0',{32:4,33:8,34:12,35:17,36:22,37:28,39:42,40:46},_m,True)}
# Brink's: his hands behind him or on his hip, his hand at his chin, an open hand
_r,_l=(2.7,.7),(-2.7,.7); _behind=(60,58,57,56,55,54,52,51,50,48,46,44)
FIX[48,'brink']={**nums('slant2.1',{**seq(0,*_behind),12:46,13:50,14:53,15:57,**{i:44 for i in range(106,116)},**seq(37,0,2,3,5,7,9,11,13,15,17),**seq(47,17,16,15,14,13),**{i:14 for i in range(52,61)},**seq(61,12,9,6,4,3,2,1,1,0)},_r,True),
 **nums('slant2.1',{**seq(25,*_behind),**{i:44 for i in range(116,126)}},_l),**nums('slant6.1',{**seq(16,2,4,5,6,7,8,12,6,0),**{i:13 for i in range(90,100)}},_l),**nums('slant6.1',{**seq(70,2,4,5,6,7,8,12),**{i:12 for i in range(77,82)}},_r,True),
 **nums('slant7.2',{i:12 for i in range(82,90)},_r,True),**nums('slant7.2',{i:12 for i in range(100,106)},_l)}
FIX[73,'brink']={**nums('slant7.2',{0:0,1:4,2:6,3:9,4:12,16:12,17:12,18:12},_r,True),**nums('slant10.1',{5:12,6:19,7:28,8:36,9:44,10:50,11:56,13:56,14:57,15:58},_r,True),12:(S,0,True)+_r}
# his arm without the hand in the other one
FIX[188,'brink']=nums('slant41.0',{8:3,9:4,10:5,11:6,12:9,13:39,14:40,15:41,16:42,17:43,**{i:12 for i in range(18,23)}},_r,True) # film 41: with his bandage
FIX[215,'brink']=nums('slant9.2',{0:62,1:66,2:70,3:74,4:78,5:82,6:87,7:92,8:110},(-2.7,-.3))
FIX[223,'brink']={**nums('slant10.2',{0:50},(196.5,168.9)),**nums('slant10.2',{1:50},(146.5,186.9))}
# the flashlight
_p=(2.8,.1); _lamp={12:0,11:2,10:5,9:8,8:11,7:14,5:22,6:19,4:29,3:34,2:40,0:47,1:49,13:12,14:15,15:18,16:20,17:22,18:28,19:33,20:38,21:43,22:50,23:51,24:52,25:54,51:54,82:49,83:47,26:57,27:62,28:68,29:74,30:70,31:66,32:62,33:58}
FIX[68,'low']={**nums('slant31.0',_lamp,_p,True),**nums('slant31.1',{34:50,35:53,36:55,37:57,38:59,39:61,40:63,41:64,42:65,43:64,44:63,45:62,46:60,47:58,48:56,49:54,50:52,64:28,65:27,66:26,67:26,68:25,69:24,70:23,71:21,72:20,73:18,74:16,75:14,76:12,77:10,78:8,79:5,80:3,81:0},(2.6,.1))}
gone(68,[i for i in range(84) if not 52<=i<=63])
# he holds the flashlight up against the bats, and ducks: only what is above the edge before him is seen
_q=(38.,5.1)
FIX[158,'low']={**nums('slant31.2',{0:0,1:26,2:28,3:29,4:30,5:32,6:33,7:35,8:37,9:42,10:45,11:47,12:50,13:53,14:58,15:63,16:67,17:69,18:71,19:73,20:75,21:76,22:77,23:78,24:80,25:82,26:85,27:87,28:89,29:91,30:93,31:95,32:97,33:99,34:100,35:97,36:94,37:91,38:88,39:85,40:82,41:78,42:72,43:58,44:45,45:39,46:33,47:28},_q),
 **nums('slant2.1',{48:7,49:12,50:18,51:20,52:18,53:15,54:12,55:11,56:9,57:6,58:2},_q)}
HOLE[158,'low']=range(0,59); gone(158,range(59))
# Brink's flashlight: out of his jacket, in both hands; he walks a step with it, turns to us, and puts it away
_w={13:-59.,30:-61.5,33:-65.,35:-67.,41:-68.5,60:-68.5,62:-68.,65:-66.,73:-64.}
# both stand behind the edges of the crack there
def _crack(x,E=((-90,-5),(-62,-5),(-57,2),(-14,3),(-9,-1),(-3,-5),(1,-10),(20,-10))): import numpy as np; return float(np.interp(x,[a for a,_ in E],[b for _,b in E]))
FIX[137,'brink']=nums('slant9.1',{**seq(14,3,6,9,12,15,19,22,25,28,31,34,37,40,43,45,47),**seq(30,28,30,33,36,39,42,44,46,47,48,49,51),42:51,**seq(61,42,34,29,26,23,19,14,10,7,5,3,1,0)},{i:(x,.7 if i<33 or i>63 else -.3) for i,x in _w.items()},True,rim=_crack)
FIX[138,'brink']=nums('slant9.1',seq(0,0,3,6,9,11,13,16,19,21,23,26,29,33,37,40,43,46,50),(-1.7,-.3))
gone(137,[*range(14,43),*range(61,74)]); gone(138,range(18))
# he stretches, and shows what he has got; he leans on a plate and works on it
FIX[20,'low']=nums('slant36.0',{0:0,1:5,2:12,3:16,4:20,5:24,6:28,7:48,8:55,9:57,10:59,11:61},(-1.8,.1))
FIX[98,'low']=nums('slant36.1',{0:0,1:2,2:4,3:8,4:12,5:17,6:8,7:5,8:3,9:1},(1.2,2.1))
# Brink comes to himself and gets up
FIX[67,'low']={i:None for i in range(41)}
FIX[67,'brink']=nums('slant3.1',{**ramp(0,8,44,37),**ramp(9,13,36,33),**ramp(14,18,32,30),**seq(19,29,28,27,26,24,22,20,18,17,15,13,11,10,9,8,7,6,5,3,2,0)},(169.7,130.7),True)
FIX[311,'brink']=nums('slant1.2',{0:3},(47.3,18.7))
# the shovel is put aside, or taken
FIX[45,'low']=nums('slant35.2',seq(0,50,42,39,37,36,35,34,33,32,31,30,29,28,27,26,25,23,21,19,17,14,10,5),(2.2,.1),True); gone(45,range(23))
# he digs with his hands before the wall
FIX[151,'low']=nums('slant32.1',{0:0,1:3,2:6,3:8,4:10,5:11,**ramp(6,22,12,38),**ramp(23,39,37,13)},{0:(74.3,143.3),1:(73.2,143.),2:(70.4,142.4),3:(66.6,141.9),4:(64.6,141.6)},True)
# the blue sphere
FIX[52,'low']=nums('slant32.0',{**seq(0,0,2,3,4,5,6,7,8,9,11,13,15,18),13:20,14:21,15:23,16:22,17:0,19:18,20:19},(5.2,1.2),True)
gone(52,range(8,13)); gone(52,range(13,17),lambda q,x,y:~((q[...,1]>q[...,0]+30)&(q[...,1]>q[...,2]+20))); gone(52,(19,20))
# he looks into the hole, one knee on the ground
FIX[37,'low']=nums('slant32.2',seq(0,0,2,4,5,6,7,8,9,10,11,12,14,17,20),(3.2,.1))
# he throws the crystal away
FIX[261,'low']=nums('slant30.2',{**seq(0,31,28,26,24,22,20,18,17,16,15,14,13,12,11,9,7,6,5,4,3,2,1),**{i:0 for i in range(22,32)}},{0:(3.3,54.3),20:(3.3,54.3),23:(8.3,55.3)},True); gone(261,range(6,15))
# he raises both hands to something above him and pushes it aside, with a step along
FIX[260,'low']=nums('back5.1',{0:0,1:3,2:5,3:8,4:11,5:14,6:17,7:18,8:20,9:47,10:50,11:52,12:0},{0:(-.7,.3),1:(1.,.3),2:(4.,.3),3:(9.,.3),4:(14.,.3),5:(17.5,.3),6:(20.,.3),12:(20.6,.3)},True); FIX[260,'low'][12]=('back5.1',0,True,-.7,.3)
# he swims under water: far away and small at first, nearer, past us, and away to the left. L: picture -> (clip, number, middle of him, how large, turned)
import json,os
_M=json.load(open('/home/claude/work/drawn/match/swim.json'))
def swims(c,p,clip,L,m=False,**how):
    from edits import SIZE
    I=sorted(L); r={}
    for a,b in zip(I,I[1:]+I[-1:]):
        for i in range(a,max(b,a+1)):
            t=(i-a)/max(1,b-a); n,cx,cy,s,w=[u+(v-u)*t for u,v in zip(L[a],L[b])]; n=int(round(n)); mx,my,_,_=_M['%s#%d'%(clip.replace('27.1','27.0'),n)]; h=dict(how); r[i]=(clip,n,m,round(cx-(-mx if m else mx)*s,2),round(cy-my*s,2))+(({**h,**({'spin':int(round(w))} if round(w) else {})},) if h or round(w) else ()); _size[c,p][i]=round(s,3)
    I=sorted(_size[c,p]); SIZE[c,p]=[(i,_size[c,p][i]) for i in I]; return r
_size={(77,'low'):{}}
FIX[77,'low']={**swims(77,'low','side27.1',{4:(28,44,14,.22,24),6:(30,50,21,.22,20),9:(31,58,27,.23,12)},True),**swims(77,'low','slant27.1',{10:(58,61,28,.23,0),12:(52,64,29,.23,0),14:(46,66,29.6,.23,0)},True),**swims(77,'low','slant27.1',{15:(44,67.5,30,.23,0),17:(39,69,31,.23,0),21:(31,71,31,.23,0),23:(37,71,31.7,.235,0),24:(44,71,32,.24,0),25:(50,69,32,.25,0),26:(58,65.5,33.3,.27,0)}),
 **swims(77,'low','side27.1',{27:(1,62,35,.29,0),30:(9,53,40,.34,0),33:(19,40,46,.42,0),36:(28,25,47,.46,0),38:(31,18.6,47.8,.475,0)}),**swims(77,'low','slant27.1',{39:(58,16,48,.49,0),41:(54,12,48,.53,0),43:(49,7.4,47,.56,0),45:(43,2,45,.6,0),48:(33,-5.4,44.4,.635,0),50:(28,-10,44,.66,0),53:(41,-15,42,.7,0),55:(50,-18,36,.74,0),57:(58,-26,33,.78,0)}),
 **swims(77,'low','side27.1',{58:(3,-34,34,.8,8),60:(9,-60,30,.82,6),62:(16,-92,24,.82,4),64:(25,-130,18,.8,0),66:(31,-154,15,.72,0),68:(38,-166,13,.62,0),70:(44,-174,10,.54,0),72:(50,-181,8,.46,0),75:(57,-189,5,.38,0),78:(61,-198,2,.32,0)})}
def _swimmer(q,x,y):
    "what the game has drawn of him, with the light around him; not the bubbles, the splash and his shadow on the bottom of the lake"
    import numpy as np; from scipy import ndimage as nd
    q=q.astype(int); on=q.sum(-1)>0; r,g,b=q[...,0],q[...,1],q[...,2]; warm=on&(r>g+18)&(r>60); splash=(g>170)&(b>140)&(r<140)
    if (splash&on).sum()>500: # he has just dived in: only himself
        m=warm|(on&(r+g<90)&(b<130)); m=nd.binary_closing(m,iterations=1)&on; l,n=nd.label(m,np.ones((3,3))); k=set(np.unique(l[warm]))-{0}; return np.isin(l,list(k))
    l,n=nd.label(on,np.ones((3,3))); k=set(np.unique(l[warm]))-{0}; return np.isin(l,list(k))
gone(77,range(4,79),_swimmer); gone(77,(79,80,81)); FIX[77,'low'].update({i:None for i in (79,80,81)})
# Brink's hand is in the crack of the wall all the time; he tugs at it, takes hold of his arm, sets a foot against the wall
_b=(18.2,-1.)
FIX[173,'brink']=nums('slant7.1',{**seq(0,12,12,11,13,11,12,12,12,13,14,15,16,17,17,16,18,18,17,16,16,17,18,16),**seq(23,12,12,13,14,15,16,17,18,19,20,21,22,23,24),**seq(37,26,28,30,32,34,36,38,40,39,37,34,31,28,26),**seq(51,22,20,18,16,15,14,13,12)},_b)
_b=(88.2,21.)
FIX[174,'brink']=nums('slant7.1',{**ramp(19,30,12,14),**{i:12+(i//3)%3 for i in range(31,43)},47:12,48:13,49:13},_b)
# Low has the jaw bone behind his back, brings it out, and goes there with it
_u,_v=(18.8,26.1),(55.8,25.1); _t={i:58+(i*5)%17 for i in range(31,50)}
FIX[174,'low']={**nums('slant28.0',{**seq(0,20,20,22,24,26,28,30,31,32,34,36,38,40,42,44,47,50,53,56),43:57,44:59,45:61,46:58},_u,True),**nums('slant28.1',ramp(19,29,84,60),{19:(20.,26.1),29:_v},True),**nums('slant28.0',{30:56,**{i:_t[i] for i in range(31,43)},47:57,48:60,49:58},_v,True)}
gone(174,range(50)); QUICK.add((174,'low'))
# both push the door aside: seen through the opening
def _x(i): return {5:-92,6:-86,7:-82,8:-80,9:-80,10:-80,11:-76,12:-74}.get(i,-73)
FIX[230,'brink']={**{i:('slant7.0',n,True,_x(i)+1-26.5,11.) for i,n in zip(range(5,23),(8,11,14,17,19,21,25,28,31,34,37,40,42,44,46,48,49,50))},**nums('slant7.0',{23:52,24:54,25:55,26:57,27:58,28:59},{23:(-99.5,11.),25:(-103.,11.),28:(-107.,11.)},True)}
FIX[230,'low']={**{i:('front29.2',n,True,_x(i)+1-22.7,11.2) for i,n in zip(range(5,14),(8,10,12,14,17,19,22,27,32))},**nums('front29.2',{14:38,15:41,16:43,17:45,18:47,19:49,20:51,**{i:52 for i in range(21,29)}},{14:(-94.,11.2),16:(-91.,11.2),18:(-87.5,11.2),19:(-86.5,11.2)},True)}
EDGE[230,'brink']=EDGE[230,'low']=(range(5,29),-105,999)
gone(230,range(0,6),lambda q,x,y:q[...,0]>165) # fingers on the door, before anybody is seen there
# behind the rock: he goes down until only his eyes are above it, and comes up again
_R={120:104,124:106,127:104,129:100,131:98.5,134:96.5,137:94.5,141:92.5,146:93,150:92,153:90.5,157:89,164:88}
def rock(x,R=tuple(sorted(_R.items()))):
    import numpy as np
    return float(np.interp(x,[a for a,_ in R],[b for _,b in R]))
def rock2(x): return min(rock(x),98.)
# the same rock from where he comes: he steps down behind it
def rock0(x,R=tuple(sorted({**{94:145,96:118,98:115.5,100:113.5,102:111.5,104:109.7,108:107.5,112:103.7,114:102.5,121:102.7},**{k:v for k,v in _R.items() if k>121}}.items()))): return rock(x,R)
_h=(144.,131.5); _d={20:(124.5,121.5),21:(129.3,121.3),22:(133.,121.),23:(135.3,121.7),24:(137.4,122.4),25:(139.2,123.1),26:(140.5,123.8),27:(142.5,130.),28:_h}
FIX[104,'low']={**nums('walk_side',{i:12 for i in range(4,20)},{4:(33.5,132.),6:(43.,128.5),8:(53.,125.7),10:(66.,123.4),12:(79.5,121.6),14:(91.,120.),16:(101.5,119.),19:(118.5,118.3)},True,rim=rock0),**nums('front29.0',{20:2,21:3,22:4,23:4,24:5,25:6,26:7,27:9,28:12,0:15},_d,rim=rock0)}; FIX[104,'low'][0]=('front29.0',15,False)+_h+({'rim':rock},)
_p={6:(45.6,160.5),7:(45.,160.4),8:(44.3,160.),9:(43.,157.8),10:(41.4,157.),12:(41.,155.8),13:(39.5,153.5),14:(37.4,149.),15:(37.4,144.2),16:(38.3,140.8),17:(40.3,138.3),18:(42.3,135.9),19:(45.3,132.5),20:(49.8,129.4),21:(54.2,127.3),22:(60.,126.),23:(66.4,125.1),24:(73.2,124.),25:(79.5,122.),26:(85.2,120.6),28:(95.7,119.5),31:(112.8,118.4),32:(118.5,118.3)}
FIX[107,'low']={**nums('front29.1',seq(0,8,14,18,21,24,27),(45.8,160.6),True),**nums('walk_back',{i:12 for i in (6,7,17,18)},_p),**nums('walk_behind',{i:12 for i in range(8,17)},_p),**nums('walk_side',{i:12 for i in range(19,33)},_p,True,rim=rock0),**nums('front29.0',{33:2,34:3,35:4,36:4,37:5,38:6,39:7,40:9,41:13},{33:(124.5,121.5),34:(129.3,121.3),35:(133.,121.),36:(135.3,121.7),37:(137.3,122.4),38:(138.9,123.1),39:(140.5,123.8),40:(142.5,130.),41:_h},rim=rock0)}
FIX[114,'low']=nums('front29.0',{**seq(0,15,17,19,21,23,26,30),7:67,8:69,9:72,10:75,11:79,12:82,13:85},{0:_h,8:_h,9:(144.,131.),10:(143.7,129.),11:(143.2,122.),12:(142.6,117.),13:(142.,112.)},rim=rock)
for i_ in (11,12,13): FIX[114,'low'][i_]=FIX[114,'low'][i_][:5]+({'rim':rock2},)
# Maggie lies there dead, and Low kneels behind her: he holds the crystal over her, it opens, he steps back to her feet and watches. She is the painting she has been, as long as she does not glow
_z,_f=(187.9,147.4),(165.9,153.8); _g={**seq(0,0,1,2,3,3,4,5,6,8,10,12,15,17,19,20,22,22,23,23,24,24,24,24,23,23,22,21,19,16,13,9,5,0)}
FIX[199,'low']={**nums('slant30.1',_g,_z,True),**nums('walk_side',{i:12 for i in range(33,43)},{33:(186.5,147.6),36:(176.5,149.6),39:(167.,152.),41:(162.,153.6),42:(161.8,153.7)}),**nums(S,{i:0 for i in range(43,86)},{43:(163.,153.8),46:_f},True),86:('idle_front',0,True)+_z}
FIX[199,'maggie']=FIX[199,'brink']={i:None for i in range(87)}
def _glow(A,i):
    import glow; from acts import art
    return glow.paint(art(A,601),i)
PAINT['glow']=_glow; ALSO.update({(199,i):[(601,170.25,139.,.8)] for i in [*range(0,51),84,85,86]}); ALSO.update({(199,i):[(('glow',i),170.25-26*.1,139.-26*.1,.8)] for i in range(51,84)}); ALSO.update({(189,i):[(601,9.25,39.,.8)] for i in range(45)})
gone(199,[*range(0,15),*range(27,87)]); gone(199,range(15,27),lambda q,x,y:~((q[...,1]>150)&(q[...,1]>q[...,2]+40)))
FIX[189,'low']=nums('slant30.4',{**{i:(24,25,26,25,24,23)[(i//4)%6] for i in range(23)},**ramp(23,28,24,20),**seq(29,19,18,17,16,15,14,12,10,8,6,4,2,0,0,0,0)},(27.9,47.4),True); gone(189,range(45))
# he digs, one load after the other: after the last drawing comes the first one again
FIX[55,'low']=nums('slant35.3',{0:23,1:23,2:24,3:25,4:0,5:3,6:5,7:7,8:9,9:11,10:13,11:14,12:15,13:16,14:17,15:18,16:18,17:19,18:20,19:23,20:23},(.8,-.9),True); gone(55,range(21))
_b=(4.4,1.2)
FIX[44,'brink']={**nums('slant38.2',{0:27,1:31,2:33},_b,True),**nums('slant38.3',{3:18,4:19,5:20,6:21,7:22,8:23,9:0,10:2,11:3,12:4,13:5,14:6,15:7,16:8,17:9,18:10,19:11,20:12,21:14,22:15,23:17},_b,True)}; gone(44,range(24))
FIX[46,'brink']=nums('slant38.1',{0:0,1:24,2:27,3:29,4:30,5:31,6:32,7:33,8:36,9:39,10:42,11:45,12:48,13:51,14:55,15:0},{0:(4.,.7),14:(4.,.7),15:(103.7,20.7)},True); gone(46,range(16))
FIX[45,'low'][23]=('slant35.2',50,True,98.8,21.2); gone(45,(23,))
# the blade stands in the sand where he has planted it, and comes out of it again when Brink takes the shovel
def _sand(a,b,y): return {'rim':lambda x:float(np.interp(x,(a-9.,a-6.6,a-4.,a-1.8,a,b),(y-.3,y+.2,y-.3,y+.1,y,4.)))}
FIX[45,'low'].update({i:FIX[45,'low'][i][:5]+(_sand(-11.5,-10.3,{9:-.6,10:-1.8,11:-3.}.get(i,-4.2)),) for i in range(9,23)})
FIX[46,'brink'].update({i:FIX[46,'brink'][i][:5]+(_sand(-9.9,-8.4,{6:-2.2,7:-.8}.get(i,-3.2)),) for i in range(0,8)})
FIX[47,'maggie'].update(nums('slant8.1',{8:3,14:3},_m,True))
# the jammed door once more, with a bone and a shovel that were in his hands from the beginning. He steps back a little while he takes them out; what he has pushed into the crack at 58 is not seen
_n={1:3,2:5,3:7,4:8,5:9,6:10,7:12,8:13,9:13,10:17,11:20,12:15,13:12,14:12,15:9,16:8,17:7,18:5}; _x_={0:41.,1:40.,2:37.8,3:35.8,16:35.8,17:36.5,18:38.8}
_n2={22:3,23:4,24:6,25:7,26:8,27:9,28:9,29:10,30:10,31:12,32:15,33:12,34:10,35:9,36:9,37:8,38:7,39:6,40:4}; _x2={22:40.,23:38.,24:35.8,37:35.8,38:35.8,39:37.,40:39.4}
_at=lambda q,i:(round(float(__import__('numpy').interp(i,sorted(q),[q[k] for k in sorted(q)])),2),21.2)
FIX[94,'low'].update({**{i:('back34.0',n,False)+_at(_x_,i) for i,n in _n.items()},**{i:('back34.1',n,False)+_at(_x2,i) for i,n in _n2.items()}})
EDGE[94,'low']=([*range(6,15),*range(27,37)],-999,58)
# The cover in the big room: he takes the bone out, lifts it over his head and strikes the cover off with it
FIX[72,'low'].update({**nums('back39.2',seq(12,3,8,12,15,18,21,25,29,33,36,39,42,45),(-52.,9.9)),**nums('back39.0',seq(25,40,33,31,28,24,19,14,12,10,8,6,4,2,0),(-52.,9.9))})
# The game holds many of its pictures for half a second. Where nothing is touched meanwhile the movement goes on through them, see even.py
def even(c,p,a,b,share=1.):
    "between the pictures a and b the numbers go on with the time. share: how much of that"
    import seq; K=seq.played(c); ix={k:i for i,k in enumerate(K)}; F=FIX[c,p]
    for _,_,_,L in seq.real().get(c,[]):
        t=0.; T={}
        for k,n in L:
            i=ix.get(k)
            if i is not None and i not in T: T[i]=t
            t+=n/10.
        if a in T and b in T and T[b]>T[a]:
            for i in range(min(a,b)+1,max(a,b)):
                if i in T and i in F and F[i][0]==F[a][0] and T[a]<T[i]<T[b]: n=F[a][1]+(F[b][1]-F[a][1])*(T[i]-T[a])/(T[b]-T[a]); F[i]=(F[i][0],int(round(F[i][1]*(1-share)+n*share)))+tuple(F[i][2:])
            return
    raise ValueError('scene %d never goes from %d to %d'%(c,a,b))
for c_ in (57,103): even(c_,'low',1,14)
even(138,'brink',0,17); even(137,'brink',20,28); even(158,'low',0,22); even(199,'low',2,21,.8); even(33,'brink',24,30); even(55,'low',4,19,.7)
# Maggie takes hold of Brink from behind and pulls him away: both of them really step back. The film ends beside the spot where it begins
FIX[53,'maggie']={**{i:(S,0,True,-127.6,15.9) for i in range(0,10)},**{i:(S,0,True,-118.4,15.9) for i in range(10,14)},**nums('slant40.2',seq(14,2,4,5,6,7,8,9,10,12,15,18,21,24,27,31,35,40,42,45,48,51),(-118.4,15.9),True),**{i:(S,0,True,-137.6,16.3) for i in range(35,151)}}
FIX[53,'brink'].update({**nums('slant40.0',seq(22,1,4,7,10,13,16,18,20,24,26),(-98.,12.9),True),**{i:(S,0,True,-117.3,13.3) for i in range(32,107)}})
# He shrinks back, one long step
FIX[260,'low'].update(nums('back40.1',seq(0,0,3,6,9,13,17,22,29,36,41,45,48),(-.7,.3),True)); FIX[260,'low'].update(nums('back40.1',seq(13,0,3,6,9,13,17,22,29,36,41,45),(.7,.3))) # in the game he looks to the left there, and steps back to the right
# He crawls out of the water, on his hands first, kneels there, gets up and goes a few steps: one movement from the first picture to the last. What is still in the water is not seen
def _shore(x): return 12.5 if x<=44 else max(6.,12.5-(x-44)*.55)
def _knees(x): return 13. if x<=38 else max(5.5,13.-(x-38)*.62)
_up9=[54,54,53,53,52,51,50,48,46,43,28,25,22,21,21,21,20,20,20,19,18,17,16,15,14,13,12,11,10,9,7,6,5,3,2,0]
_at9={0:(74.5,30.),1:(73.,28.5),2:(70.,26.),3:(67.5,23.),4:(65.5,21.),6:(64.5,20.),7:(63.5,18.5),8:(61.5,17.),9:(59.5,14.),10:(58.,12.5),11:(57.,12.5),12:(54.,12.),13:(51.,12.),20:(48.5,12.),25:(47.,12.),30:(45.,12.),35:(44.,12.),37:(43.,12.),47:(4.,1.6),48:(2.,1.)}
for o_,dx_,dy_ in ((49,0.,0.),(0,-21.5,-12.)):
    a_={o_+i:(x+dx_,y+dy_) for i,(x,y) in _at9.items()}; r_=lambda x,f=_shore,dx_=dx_,dy_=dy_:f(x-dx_)+dy_; k_=lambda x,f=_knees,dx_=dx_,dy_=dy_:f(x-dx_)+dy_
    FIX.setdefault((100,'low'),{}).update({**nums('side9.1',{o_+i:_up9[i] for i in range(10)},a_,rim=r_),**nums('side9.1',{o_+i:_up9[i] for i in range(10,36)},a_,rim=k_),**nums('idle_side',{o_+i:0 for i in (36,37)},a_,rim=k_),**nums('walk_side',{o_+i:12 for i in range(38,48)},a_,rim=k_),o_+48:('idle_front',0,False)+a_[o_+48]})
# He pries the boulder loose with the shovel: from under it, then with all his weight, then he takes it over his shoulder and looks. The rock before him hides the rest
import numpy as _np
from ridge import RIDGE as _RIDGE
_rock172=lambda x:float(_np.interp(x,[a for a,_ in _RIDGE[172]],[b for _,b in _RIDGE[172]]))
def _p172(i): return i if i<=9 else 8 if i==10 else i-1
_w172={0:(256.,76.),3:(257.,76.),5:(256.,76.),8:(251.5,76.),12:(253.,76.),15:(256.,77.),17:(256.,82.),19:(258.,88.),23:(259.,88.),25:(256.,78.),29:(258.5,76.),30:(249.,75.),33:(250.,75.),36:(254.,75.),37:(255.,74.),40:(256.,67.5),45:(256.,67.5),46:(257.,70.),47:(259.,73.),49:(266.,75.),51:(268.,75.),53:(264.,73.),56:(267.5,76.),60:(268.,76.)}
def _l172(i): I=sorted(_w172); return tuple(round(float(_np.interp(i,I,[_w172[k][j] for k in I])),2) for j in (0,1))
_s172={**{i:('shovel15.0',n) for i,n in zip(range(0,17),(3,5,7,8,9,10,11,13,14,16,14,18,20,22,23,25,27))},**{i:('shovel15.1',n) for i,n in zip(range(17,24),(5,7,8,9,10,12,13))},**{i:('shovel15.0',n) for i,n in zip(range(24,37),(28,29,30,31,32,33,34,35,36,37,40,43,46))},
 **{i:('shovel13.2',n) for i,n in zip(range(37,69),(2,4,6,8,8,9,11,12,14,16,18,20,22,24,27,29,31,40,43,45,47,49,51,51,51,51,51,51,51,51,51,51))}}
FIX[172,'low']={_p172(i):(c,n,False)+_l172(i)+({'rim':_rock172},) for i,(c,n) in _s172.items()}; FIX[172,'low'][68]=('shovel13.2',51,False,268.,76.,{'rim':_rock172}); FIX[172,'low'][69]=FIX[172,'low'][0] # he stands there before it begins
# Brink leaps over the crack: he crouches, throws his arms out, crouches again on the other side
_b137={0:(-63.5,.2),4:(-62.,.2),5:(-57.,-5.),6:(-49.,-9.),7:(-38.,-9.5),8:(-25.,-8.),9:(-14.,-5.5),10:(-3.,-3.),11:(.3,-2.8)}
FIX[137,'brink'].update({**nums(S,{46:0},_b137[0],True,rim=_crack),**nums('slant2.2',{47:1,48:2,49:3,50:4,51:6,52:8,53:9,54:9,55:7,56:4,57:3,58:1},{46+i:q for i,q in _b137.items()},True,rim=_crack),**nums(S,{59:0,60:0},_b137[11],True,rim=_crack)})
_a137={0:(0.,-2.8),4:(-2.,-2.8),5:(-11.,-5.),6:(-18.,-8.5),7:(-28.,-9.),8:(-39.,-7.5),9:(-49.,-5.),10:(-54.,-1.5),11:(-57.,0.),13:(-59.,.2)} # and back
FIX[137,'brink'].update({**nums(S,{0:0},_a137[0],rim=_crack),**nums('slant2.2',{1:1,2:2,3:3,4:4,5:7,6:9,7:9,8:8,9:6,10:4,11:3,12:1},_a137,rim=_crack),13:(S,0,True)+_a137[13]+({'rim':_crack},)})
# Maggie is out of breath, and straightens up
FIX[70,'maggie']={**nums('slant2.2',{0:13,1:12,2:11,3:9,4:6,5:3,6:1},(-1.,.6)),**nums(S,{7:0,8:0},(-1.,.6))}
# Low looks over the rock at what comes down there
FIX[105,'low']=nums('front29.0',{i:(68,68,69,69,70,70,70,69,69,68)[i%10] for i in range(10)},_h,rim=rock)
# ---- The films 42 and 43
import numpy as np
from edits import OLD
# He climbs onto the ledge: one foot goes up, he pushes himself off with the other one, it follows, and he straightens up. The ledge is higher than the box in the film was: he jumps by what is missing
_z=np.load('/home/claude/work/drawn/out/act_low_back42.0.npz'); _rise=_z['up']*float(_z['sy'])/8
def climbs(a,s,e,N=(0,2,5,8,11,14,18,22,26,30,43,46,50)):
    ease=lambda u:(lambda v:v*v*(3-2*v))(min(1.,max(0.,u))); more=(s[1]-e[1])-float(_rise[0]); r={}
    for i,n in enumerate(N): w=ease((n-11)/7.); r[a+i]=('back42.0',n,True,round(s[0]+(e[0]-s[0])*w,1),round(e[1]+float(_rise[n])+more*(1-ease((n-7)/6.)),1))
    return r
for c_,a_,s_,e_ in ((164,0,(94.2,170.6),(109.5,134.8)),(262,23,(98.2,173.6),(113.5,137.8))): FIX[c_,'low'].update({**climbs(a_,s_,e_),a_+13:('idle_side',0,True)+e_,a_+14:('idle_side',0,True)+e_})
for c_,a_,s_,e_ in ((164,44,(94.2,170.6),(113.8,137.7)),(263,16,(96.2,172.6),(115.8,139.7))): FIX[c_,'low'].update({**climbs(a_,s_,e_),a_+13:('idle_side',0,True)+e_,a_+14:('idle_side',0,True)+e_,a_+15:(S,0,True)+e_})
FIX[262,'low'].update({**climbs(23,(98.2,173.6),(113.5,137.8),(0,3,6,10,15,21,29,45,50,54)),**{i:('idle_side',0,True,113.5,137.8) for i in range(33,38)}}) # she waits for his hand: he has to turn round to her before he bends down
# Out of the hole on all fours, and from there into a squat, with his face to the hole: he does not get up in between
_h34=line({12:(96.7,29.5),13:(94.5,29.5),14:(91.5,29.6),15:(91.5,29.6),16:(91.,29.7),17:(90.,29.8),18:(88.5,29.9),20:(86.,30.),24:(82.9,30.1),25:(82.6,30.1)})
# what is still in the hole is hidden by its edge: his arms lie over it, the rest of him comes out behind it
def _edge34(i):
    L={16:26.3,17:27.2,18:28.2,19:29.4}.get(i,25.5)
    def f(x):
        a=(L if i<4 else 28.5 if i==4 else 99. if x<84 else 99.+(L-99.)*(x-84)/4) if x<88 and not (i==4 and x>=86) else L
        return min(a,L-(x-98)*3.2 if x<=103 else -60.) if i<=12 and x>98 else a
    return f
HOLE.pop((34,'low'),None)
FIX[34,'low'].update({i:('side9.1',n,False,x,y,{'rim':_edge34(i)}) for i,(n,x,y) in {0:(44,112.,40.5),1:(44,112.,39.),2:(44,112.2,37.),3:(43,112.4,33.5),4:(41,112.5,31.),5:(37,112.4,29.2),6:(32,111.6,28.7),7:(29,110.4,28.6),8:(26,108.8,28.6),9:(24,106.2,28.8),10:(22,103.2,29.1),11:(20,100.,29.3),12:(18,96.7,29.5)}.items()})
FIX[34,'low'].update({i:('slant43.1',n,False)+tuple(_h34[min(i,25)])+(({'rim':_edge34(i)},) if i<20 else ()) for i,n in {13:4,14:9,15:14,16:18,17:22,18:26,19:29,20:32,21:35,22:38,23:42,24:45,25:48,26:50,27:52,28:54,29:55,30:56,31:57,93:57}.items()})
FIX[34,'low'].update({i:(c,n,True,64.,31.5) for i,(c,n) in {58:('slant12.2',3),59:('slant12.2',6),60:('slant12.2',8),61:('slant21.0',19),62:('slant21.0',16),63:('slant21.0',12),64:('slant21.0',9),65:('slant21.0',5),121:('slant21.0',8),122:('slant21.0',14),123:('slant21.0',19),124:('slant12.2',8),125:('slant12.2',4),126:(S,0)}.items()})
# He lands beside Brink, turns round without getting up, and kneels
FIX[58,'low'].update({**{i:('back20.0',n,True)+tuple(p)+({'above':True},) for i,n,p in zip(range(21,26),(26,27,28,29,30),line({21:(187.,100.),25:(194.,109.)}).values())},**nums('back20.0',{26:32,27:34,28:36,29:38,30:39},{25:(194.,109.),28:(198.5,120.),30:(202.1,130.)},True),
 **nums('slant43.2',{31:2,32:6,33:11,34:17,35:22,36:26,37:29,38:32,39:35,40:38,41:42},(202.,130.)),**nums('slant2.2',ramp(42,58,16,28),(206.,130.))})
FIX[58,'low'].update({i:('back20.0',8,True,178.,y,{'above':21.5}) for i,y in ((0,32.),(1,38.))})
FIX[58,'maggie'].update({i:('slant7.0',14,True,159.,y,{'above':21.5}) for i,y in ((24,35.),(25,40.))})
# Maggie runs to the edge and throws herself over it, he comes too late and falls on his knees
_hip=(np.load('/home/claude/work/drawn/out/act_mag_slant43.0.npz')['J'][:,23:25].mean(1)/8)
def falls(L): # picture -> (number, where her hips are, turned, how large)
    return {i:('slant43.0',n,True,round(float(x+_hip[n][0]*k),1),round(float(y-_hip[n][1]*k),1))+(({**({'spin':w} if w else {}),**({'size':k} if k!=1 else {})},) if w or k!=1 else ()) for i,(n,x,y,w,k) in L.items()}
FIX[204,'maggie'].update({**nums('slant43.0',{15:6,16:8,17:10},(208.,104.),True),**falls({18:(12,229.5,73.,0,1),19:(14,233.,72.5,-6,1),20:(16,236.5,74.5,-14,1),21:(18,239.,79.,-24,1),22:(20,241.,86.,-36,1),23:(22,242.5,96.,-48,1),24:(23,243.5,110.,-58,.95),25:(24,244.,127.,-66,.85),26:(25,244.,148.,-72,.66),27:(26,244.,176.,-76,.45)})})
FIX[204,'low'].update({**{i:('slant14.2',n,True) for i,n in {42:5,43:9,44:12,45:15,46:18,**ramp(47,57,20,60)}.items()}})
# He takes hold of the loop of the wire above him, pulls it down with his weight, and lets go of it
OLD.pop((50,'low'),None)
FIX[50,'low']={**nums('idle_back',{i:0 for i in (0,1,2,3)},(0.,.3),True),**nums('back42.1',{**seq(4,3,4,5,6,7),9:21,10:22,**ramp(11,17,22,24),**ramp(18,24,25,31),25:33,26:35,27:37,28:39,29:41,30:43,31:45,32:47,33:49,34:51,35:53},(0.,.3),True),**nums('idle_back',{i:0 for i in range(36,45)},(0.,.3),True)}
FIX[53,'low'].update({i:q[:3]+(q[3]-5.,q[4]-2.3)+q[5:] for i,q in FIX[53,'low'].items() if i<50}); FIX[53,'low'].update(nums('walk_side',{i:12 for i in range(50,62)},{50:(19.5,24.),54:(6.5,23.5),58:(-6.,21.4),61:(-13.4,19.8)}))
# Brink wakes and raises himself
FIX[67,'brink']=nums('slant3.1',{**ramp(0,4,44,38),**ramp(5,8,37,34),**ramp(9,15,33,30),**ramp(16,18,30,29),**seq(19,29,28,27,26,24,22,20,18,17,15,13,11,10,9,8,7,6,5,3,2,0)},(169.7,130.7),True)
# Brink reaches into the machine with the arm that he has left nothing of but a bandage, in one long step (film 41), and comes back
_n306=(157.,134.5)
FIX[306,'brink']={**nums(S,{0:0,18:0},_n306,True),**nums('slant41.1',{1:3,2:4,3:5,4:6,5:8,6:10,7:12,8:14,9:16,10:18,11:20,12:18,13:16,14:14,15:38,16:40,17:42,19:22,20:24,21:26,22:28,23:30,24:28,25:26,26:24},_n306,True)}
# He gathers the crystals from the ground, presses them to his chest, jumps up and runs away with them (film 44). What is on the ground lies behind the edge
_r126={'rim':lambda x:np.interp(x,(96.,101.,104.6,108.6,113.1,117.6,121.,126.2,131.6,135.1,138.7,143.,149.3,157.3,161.8,168.,172.,190.),(79.,77.,74.9,72.9,72.1,73.5,73.9,71.9,70.8,70.5,71.2,70.9,70.3,70.8,71.1,71.6,72.8,73.))} # the edge of the rock as it is in the room
FIX[126,'brink'].update({**{i:('slant44.0',n,True,165.,88.,_r126) for i,n in {47:0,48:1,49:4,50:8,51:12,52:17,53:18,54:19}.items()},**{i:('slant44.1',n,True,165.,88.,_r126) for i,n in {55:25,56:32,57:38}.items()},**{i:('slant44.2',n,False,x,y,_r126) for i,n,x,y in ((58,10,141.,80.),(59,11,133.,80.),(60,13,123.,83.),(61,14,114.,84.))}})
# ... turns round at the left and is off to the right, up the passage
FIX[126,'brink'].update({i:('slant44.2',n,True,x,y,_r126) for i,n,x,y in ((62,16,116.,83.),(63,17,121.,81.),(64,18,128.,78.),(65,20,136.,75.))})
# ---- Film 45: the rubble is a ramp, and both climb down on it, step by step. Low goes first, his face to the stones, and turns round to Brink; Maggie comes after him and goes down on her knees at his head
import seq as _sq
_T=[sum(_sq.pace(58,6,j) for j in range(i)) for i in range(75)] # when each picture comes, in tenths of a second
def _down(clip,end): # where they are at each drawing: the ground of the drawings comes up evenly, so that every boot that stands stays on its stone
    z=np.load('/home/claude/work/drawn/out/act_%s.npz'%clip); f=(z['up'].max()-z['up'])*float(z['sy'])/8; t=z['t']; return lambda fr:(int(np.argmin(np.abs(t-fr))),end-float(f[int(np.argmin(np.abs(t-fr)))]))
# The opening in the wall that they come through: down to which line the wall is, at each place
_WALL=((130,64),(138,62),(140.3,55),(143.8,27.8),(146.6,19.4),(150.3,15.3),(154,13.4),(158.6,13),(163.2,14.4),(166.5,17.1),(168.3,19.9),(170.6,23.6),(173.4,25),(177.1,24.5),(180.8,23.9),(184.5,23.6),(186.8,25.5),(188.7,29.6),(190,35.2),(191.2,39.8),(191.7,46.3),(193.3,54.6),(195,57),(202,60))
def _wall(s=0.): return lambda x: np.interp(np.where(np.asarray(x)<155,np.minimum(np.asarray(x)+s,155),x),*zip(*_WALL))
def _climb(clip,end,K,A,B,X,first,free,last,opens=None):
    """K: knots (tenth of a second, picture of the film); from A to B, both tenths, he lets himself down to where the film begins on the stones; X: knots of where he stands.
    Until free the wall hides what of him is not in the opening; from opens on his left hand comes out of it little by little. last: up to this picture of the game he is on his way, whatever the clock says"""
    at=_down(clip,end); r={}; ts,fs=zip(*K); y1=at(np.interp(B,ts,fs))[1]
    for i in range(72):
        T=_T[i]
        if T<A or i>last: continue
        T=min(T,ts[-1])
        n,y=at(float(np.interp(T,ts,fs))); u=(T-A)/(B-A)
        if u<1: y=first+(y1-first)*(1-(1-u)**1.6)
        r[i]=(clip.split('_',1)[1],n,True,round(float(np.interp(T,*zip(*X))),1),round(y,1))+(({'above':-2.,'rim':_wall(0. if opens is None else max(0.,(T-opens)*3))},) if T<free else ())
    return r
FIX[58,'low']={**_climb('low_back45.1',130.,((0,3),(14,15),(44,88),(53,123)),0,14,((0,180.),(32,180.5),(50,189.),(53,189.5)),26.,free=26,last=26),
 # he turns round, low, goes down on both knees at Brink's feet, takes hold of the stone (37-42), lifts it off the legs (43-45), lays it aside (46), and pushes away what else lies there (48-57); then he gets up
 **nums('slant43.2',{i:int(round(np.interp(_T[i],(54,66),(0,33)))) for i in range(27,33)},{27:(190.,130.3),29:(194.,130.2),32:(206.,130.)}),
 **nums('side9.1',{33:8,34:9,35:10,36:12,37:13,38:14,39:15,40:15,41:15,42:14,43:12,44:10,45:9,46:9,47:11,48:14,49:16,50:13,51:11,52:14,53:16,54:13,55:11,56:14,57:16,58:14,59:13,60:12,61:11,62:10,63:9,64:7,65:5,66:3,67:1,68:0,69:0},{33:(218.,130.),64:(218.,130.),69:(221.,130.)}),**nums(S,{70:0,71:0,72:0},(222.,130.))}
FIX[58,'maggie']={**_climb('mag_slant45.0',122.7,((48,3),(60,16),(97,104),(105,123)),48,60,((48,163.),(70,162.),(97,149.),(103,142.)),27.,free=83,last=57,opens=75),**nums('slant7.1',ramp(58,72,24,30),(134.,119.),True)}
FIX[59,'low']={i:v[:3]+(222.,130.)+tuple(v[5:]) for i,v in FIX[59,'low'].items()} # he stands beside the stone, where the game has him
KEEP.update({(58,i):(lambda q,x,y:(q[...,0]>96)&(q[...,0]>q[...,2]+56)&(q[...,1]<200)&(x>179)&(y>117)&~((x<184)&(y<123))) for i in range(73)}) # the stone alone, without the crumbs beside it
# ---- 31 Dec, evening: pictures that had no drawing of their own; the engine took the one that was most like it, and showed what it did not know as it was in 1995
# The ghost over the crystals: both stand there and look down at it, then to the right where it rises
for p_,x_,y_ in (('brink',105.3,122.7),('low',131.9,132.5)): FIX[229,p_]={i:(S,0,True,x_,y_) if 81<=i<=103 else ('idle_front',0,False,x_,y_) for i in range(105)}
FIX[229,'maggie']={i:None for i in range(105)} # the apparition has the colours of people and is none, see poses.py
# He leans over the edge of the big chest and takes the crystals out: his legs are behind the edge, his arm is not
_e232=((-84,51),(-80,48),(-74,44),(-70,40),(-66,37),(-62,35),(-58,33),(-54,31),(-50,30),(-46,28),(-43,28))
def _chest(x): return np.interp(x,*zip(*_e232))
def _chest2(x): x=np.asarray(x); return np.where(x<-50,_chest(x),np.where(x<-42,44.,4000.))
def _chest3(x): return np.where(np.asarray(x)<-42,_chest(x),44.) # his hands, but not his boots
def _chest4(x): return np.where(np.asarray(x)<-50,_chest(x),44.)
_g232=(-65.5,60.9)
FIX[232,'brink']={**nums(S,{i:0 for i in (0,1,38,39,40)},_g232,True,rim=_chest),**nums('slant17.1',{2:3,3:4,4:6},_g232,True,rim=_chest4),
 **nums('slant17.1',{5:8,6:10,7:12,8:13,9:14,10:15,11:15,12:21,13:22,14:22,15:18,16:15,17:15,18:16,19:21,20:22,21:22,22:22,23:21,24:18,25:15,26:15,27:23,28:24,29:25},_g232,True,rim=_chest2),
 **nums('slant17.1',{30:26,31:27,32:29,33:31,34:33,35:35},_g232,True,rim=_chest4),**nums('slant17.1',{36:37,37:39},_g232,True,rim=_chest3)}
KEEP.update({(232,i):(lambda q,x,y:(q[...,1]>q[...,0]+12)&(q[...,1]>q[...,2]+8)) for i in (12,19,27,28,29,30,31)}) # the crystal, as soon as his hand is where it is
gone(232,(10,11,17,18,26))
# He lies in wait behind the rock while the creature comes out of the water: as in 105, his hands on the stone. It goes by before him
for c_,I_ in ((102,range(38,91)),(106,range(15))): FIX[c_,'low']=nums('front29.0',{i:(68,68,69,69,70,70,70,69,69,68)[i%10] for i in I_},_h,rim=rock)
# He dives into the water: he swings his arms back, goes down in his knees and throws himself forward
_dive={0:0,1:5,2:7,3:8,4:10,5:12,6:14,7:17,8:20,9:24}
FIX[99,'low']={**nums('side9.2',_dive,{0:(1.,1.5),8:(2.5,1.),9:(9.,-1.5)},True),16:(S,0,True,.8,1.6)}; OLD[99,'low']=range(10,16)
FIX[117,'low']={**nums('side9.2',{i:n for i,n in _dive.items() if i},{1:(1.,1.6),8:(3.,1.),9:(12.,-2.)},True),**nums('side9.2',{22+i:n for i,n in _dive.items() if i<9},{22:(-90.,-21.4),30:(-88.,-22.)},True),0:(S,0,True,.5,2.)}; OLD[117,'low']=[*range(10,17),*range(31,39)]
SUNK[117,'low']={16:(16,0.,0.,11.7),17:(16,22.,10.,11.7),38:(38,0.,0.,-11.3),39:(38,22.,11.5,-11.3)}
FIX[117,'brink']={i:None for i in range(44)}; NOBODY.add((117,'brink')) # rings on the water and what is seen of Low in it
gone(117,[*range(9,16),*range(31,38)]) # what the water shows of him was a pink stripe
gone(117,[*range(16,22),*range(38,44)],lambda q,x,y:~(((q[...,0]<10)&(q[...,1]>140))|((q[...,0]==163)&(q[...,1]==119))|((q[...,0]==227)&(q[...,1]==135)))) # rings and foam stay, what is seen of him below does not
# Low leans over the back wall of the chest and reaches down for a crystal: nothing but his arm is before it, see chest.py
_n231={0:1,1:2,2:4,3:5,4:6,5:8,6:10,7:12,8:14,9:17,10:21,11:30,12:36,13:38,14:40,15:43,16:46,17:48,18:50,19:52}
FIX[231,'low']={**{i:('front46.0',n,False,.6,-.5) for i,n in _n231.items() if i},0:('idle_front',0,False,.4,-.5,{'rim':-27.4}),20:('idle_front',0,False,-24.6,57.,{'rim':30.1})} # he stands there: from the last drawing back to the first one he would bend down once more
HOLE.pop((231,'low'),None); gone(231,range(21))
# Brink far away in the mouth of the cave: he kneels there, his back to us, and digs in the ground. Then the bats come: he beats around his head with both arms (film 47), and runs, his arms over his head,
# to the right, round the bend, towards us and off to the left, behind the ledge and the crystal
_far=(-3.3,13.2); _digs={3:16,4:17,5:18,6:20,7:23,8:26,9:28,10:30,11:32,12:35,13:33,14:31,15:29,16:24}
FIX[155,'brink']={0:('idle_back',0,False)+_far,**nums('back5.2',{1:6,2:11,**_digs},_far)}
FIX[153,'brink']={**nums('back5.2',{0:42,1:44,2:46,3:50,4:54},_far),5:('idle_back',0,False)+_far}
_f154={17:(4,-4.,13.),18:(5,-4.,13.),19:(6,-4.,13.),20:(8,-4.,13.),21:(9,-4.,13.),22:(10,-4.,13.),23:(11,-4.,13.),24:(12,-4.,13.),25:(14,-4.,13.),26:(15,-4.,13.),27:(16,-4.,13.),28:(17,-4.,13.),29:(18,-4.,13.),30:(17,-4.,13.),31:(16,-4.,13.),32:(14,-4.,13.),33:(12,-4.5,13.),34:(9,-6.,13.),35:(6,-8.,13.)} # he takes his arms down again before he runs: from there it is a short way to the first step
_r154={36:(8,-9.5,13.),37:(10,-10.5,13.),38:(12,-11.,13.5),39:(14,-11.,15.),40:(17,-10.5,16.5),41:(19,-9.,18.),42:(21,-6.5,20.),43:(24,-2.,23.),44:(26,4.,26.5),45:(29,13.,32.),46:(31,22.,38.),47:(33,30.,43.),48:(36,36.,47.),49:(38,35.,52.),50:(41,27.,58.5),51:(43,9.,63.),52:(45,-4.,65.),53:(48,-20.,66.),54:(50,-45.,67.),55:(53,-66.,70.),56:(55,-85.,75.),57:(57,-103.,81.),58:(60,-122.,88.),59:(62,-142.,99.),60:(65,-162.,107.)}
_e57=((-113.5,99),(-113,86),(-103,70),(-102.4,33),(-94,22),(-91.5,18),(-90,18),(-84,23),(-80,29),(-76,36),(-72,40),(-70,46),(-69.5,52),(-62,54),(-54,57),(-45,61),(-35,63),(-20,65.5),(20,65))
def _ledge(x): x=np.asarray(x,float); return np.where((x<-113.5)|(x>20),4000.,np.interp(x,*zip(*_e57)))
FIX[154,'brink']={0:('idle_back',0,False)+_far,**nums('back5.2',{1:6,2:11,**_digs},_far),**{i:('slant47.0',n,True,x,y) for i,(n,x,y) in _f154.items()},**{i:('slant47.2',n,i<48,x,y)+(({'rim':_ledge},) if i>48 else ()) for i,(n,x,y) in _r154.items()}}
from edits import SIZE
SIZE[153,'brink']=SIZE[155,'brink']=[(0,.49)]; SIZE[154,'brink']=[(0,.49),(16,.49),(17,.505),(36,.51),(38,.53),(40,.55),(42,.58),(43,.62),(44,.65),(45,.71),(46,.79),(47,.86),(48,.92),(49,.96),(50,1.),(52,1.03),(54,1.06),(57,1.1),(60,1.15)]
QUICK.add((154,'brink'))
for c_,n_ in ((153,6),(154,61),(155,17)): gone(c_,range(n_))
# ---- 34 once more: they come out of the hole itself. Its near edge, in the picture as it is painted now: people are seen down to there, and stand in front of it
_rx,_ry=zip(*((63.,24.),(66.,26.),(69.,27.4),(72.,27.8),(75.6,28.),(79.2,27.6),(84.,26.7),(87.6,26.2),(90.,26.8),(96.,27.4),(99.6,27.9),(102.,28.5),(105.6,29.),(109.2,29.2),(111.,29.6),(114.,31.),(115.2,31.9),(120.,32.5),(126.,33.2),(130.8,33.8),(132.,32.3),(138.,30.7),(144.,28.2),(154.,26.4),(161.,22.)))
_edge=lambda x:float(np.interp(x,_rx,_ry))
_mine=lambda x:99. if x<81.5 else _edge(x) if x>83.5 else 99.+(_edge(x)-99.)*(x-81.5)/2 # his hands reach over it, and down into the hole
_climb=lambda x:float(np.interp(x,(75.,76.,82.,83.8),(99.,_edge(76.)+3.6,_edge(82.)+3.6,_edge(83.8)))) if x<83.8 else _edge(x) # while he climbs out: his hands lie in front of it, and what hangs down behind them is still in the hole
_x4,_y4=64.,29.7
for p_ in ('low','maggie','brink'): FIX[34,p_]={i:None for i in range(127)}; HOLE.pop((34,p_),None); EDGE.pop((34,p_),None)
# Low climbs out by himself: hands, head, his forearms on the edge, his knees; then he turns round to the others
_c4={0:57,1:56,2:55,3:53,4:51,5:49,6:47,7:45,8:43,9:40,10:37,11:34,12:31,13:29,14:27,15:24,16:21,17:18,18:15,19:13,20:11,21:9,22:8,23:6,24:5,25:3,26:1,27:0,93:0}
_g4=line({0:(88.6,27.5),10:(88.6,27.5),20:(82.6,28.3)})
FIX[34,'low'].update({i:('slant53.0',n,False)+tuple(_g4[min(i,20)])+(({'rim':_climb},) if n>9 else ()) for i,n in _c4.items()})
_n4={**{i:58*(i-28)/27 for i in range(28,56)},**{i:2+58*(i-66)/25 for i in range(66,92)}}
FIX[34,'low'].update({i+j:('slant21.0' if i<56 else 'slant21.1',int(round(n)),True,_x4,_y4,{'rim':_mine}) for i,n in _n4.items() for j in ((0,) if i<56 else (0,28))})
FIX[34,'low'].update({**{i:(S,0,True,_x4,_y4) for i in (56,92,120,126)},**nums('slant2.2',{121:38,122:41,123:44,124:47,125:50},(_x4,_y4),True)})
# Between Maggie and Brink he stays on his feet: he bends down to the hole with the movement in which he comes up with Brink, backwards. If he kneels first, he has to leap up and bend down again within a second
FIX[34,'low'].update({i:('slant21.1',n,True,_x4,_y4,{'rim':_mine}) for i,n in {57:59,58:50,59:43,60:31,61:24,62:18,63:14,64:9,65:4}.items()})
def _comes(clip,p,x,y,size):
    r={}
    for i,n in _n4.items():
        k=int(round(n))-15
        if (i<56)!=(p=='maggie') or k<0: continue
        for j in (0,) if i<56 else (0,28): r[i+j]=(clip,k,False,x,y,{'size':size,**({'rim':_edge} if k<14 else {})})
    return r
FIX[34,'maggie'].update(_comes('behind21.0','maggie',_x4+30.26,_y4-.25,1.0251)); FIX[34,'brink'].update(_comes('back21.0','brink',_x4+33.02,_y4-.17,.9952)); FIX[34,'brink'].update({i:('idle_back',0,False,_x4+33.02,_y4-.17,{'size':.9952}) for i in (92,120)})
# she makes room for Brink: past Low, before him, and there she turns round to the hole again
_m4=line({56:(93.,29.9),57:(86.,31.3),58:(76.5,33.3),59:(67.,34.7),60:(57.5,35.4),61:(48.,35.7),62:(40.,35.4),63:(34.5,35.2)}) # at her own pace, however long he takes to bend down
FIX[34,'maggie'].update({i:('walk_side',12,False)+tuple(_m4[i]) for i in range(56,64)}); FIX[34,'maggie'].update({i:('idle_behind',0,True,34.5,35.2) for i in range(64,93)})
import edits as _e; _e.FRONT[34,'maggie']=range(56,93)
# ---- 38: he takes the communicator out of his pocket, talks and puts it back
_p38=(-1.7,-.2); FIX[38,'low']={**nums('slant52.0',{0:1,1:5,2:8,3:10,4:13,5:19,6:26,7:28,8:30,9:32,10:34,11:37,12:41},_p38,True),**nums('slant52.1',{13:100,15:94,16:102,17:110,18:88},_p38,True),14:(S,0,True)+_p38}
gone(38,range(19))
# ---- 127: Maggie hangs in the web and struggles; the web is behind her, see web.py
import web as _w
FIX[127,'maggie']=nums('slant53.1',{0:4,1:50,2:46,3:54,4:10,5:22,6:34,7:46,8:44,9:34,10:22,11:4,12:10,13:20,14:30,15:20,16:8},_w.BELT,size=_w.SIZE_)
gone(127,range(17)); PAINT['web']=lambda A:_w.web(); ALSO.update({(127,i):[(('web',),_w.X0,_w.Y0,1.)] for i in range(17)})
# ---- 71: he stands up with the rope in his hands, down the slope he walks, and below he feeds it out with both hands
_x71=(101.,118.); _y71=(103.,130.)
FIX[71,'low'].update({**nums('slant2.1',{80:22,81:25,82:28,83:32},(),True),**nums('slant23.0',{84:44,85:44},(100.7,117.7),True),
 **nums('slant23.0',{12:44,13:47,14:50,15:52,16:54,17:57},_x71,True),**nums('slant23.0',{24:3,25:5,26:8,27:10,28:12,29:14,30:16,31:14,32:12,33:10,34:8,35:5,36:3},_y71,True)})
# ---- 188: he holds the arm and lowers it, without going back in the film
FIX[188,'brink'].update(nums('slant41.0',{12:12,13:42,14:44,15:47,16:51,17:56},(2.7,.7),True))
# ---- 126: he gets up, turns round with the crystals and runs; where the way turns he stops short and turns again
FIX[126,'brink'].update({55:('slant44.1',30,True,165.,88.,_r126),56:('slant44.1',42,True,165.,88.,_r126),57:('slant44.1',44,False,163.,87.,_r126),58:('slant44.2',8,False,152.,84.,_r126),59:('slant44.2',11,False,139.,81.,_r126),60:('slant44.2',13,False,126.,83.,_r126),
 61:('slant44.1',44,False,114.,84.,_r126),62:('slant44.1',44,True,115.,83.5,_r126),63:('slant44.2',8,True,121.,81.,_r126),64:('slant44.2',11,True,128.,78.,_r126),65:('slant44.2',13,True,136.,75.,_r126)})
# ---- 178: down to the pole and up again without a leap; with it in his hands he turns round before he pushes it up
_p178=(-34.,-34.); FIX[178,'low'].update({**nums('slant2.1',{3:2,4:3,5:4,6:5,7:5,8:6,9:6,10:7,11:7},(),False),155:(S,0,False)+_p178,156:(S,0,True)+_p178,157:(S,0,True)+_p178,**nums('slant2.1',{158:4,159:7},_p178,True),160:('shovel18.2',3,True)+_p178,161:('shovel18.2',5,True)+_p178,
 205:('shovel18.2',6,True)+_p178,206:('shovel18.2',3,True)+_p178,207:('slant2.1',6,True)+_p178,208:('slant2.1',1,True)+_p178,209:(S,0,True)+_p178,
 **nums('shovel18.0',{211:42,212:44,213:50,214:50},_p178,True),**nums('shovel18.0',{215:50,216:50},_p178,False),**nums('slant12.2',{217:2,218:3,219:5,220:9,221:12},_p178,False)})
# ---- 34, 6: he is out of the hole and stands already, then he only turns round
FIX[34,'low'].update({i:(S,0,True,_x4,_y4) for i in range(121,127)})
# ---- 203: he comes running over the ledge, goes behind the block of stone, squats there, and gets up again. What of him is behind the block is not seen
_bx,_by=zip((0.,999.),(137.2,999.),(137.3,107.),(141.7,100.),(141.8,76.),(177.2,77.8),(179.5,83.3),(182.6,96.3),(186.2,108.),(186.3,999.),(500.,999.))
_block=lambda x:np.interp(x,_bx,_by)
_w203=line({0:(40.,113.),1:(56.,111.),2:(72.,109.),3:(88.,108.),4:(103.,107.),5:(117.,105.),6:(130.,102.),7:(143.,99.),8:(156.,97.5)})
FIX[203,'low']={**{i:('run_side',12,True)+tuple(_w203[i])+({'rim':_block},) for i in range(9)},9:(S,0,False,170.,97.5,{'rim':_block}),
 **nums('front7.0',{**ramp(10,14,2,8),**{i:8 for i in range(15,22)},**ramp(22,28,7,0)},(170.,97.5),False,rim=_block),29:(S,0,False,170.,97.5,{'rim':_block})}
HOLE.pop((203,'low'),None) # the block alone hides him
# ---- film 54: he comes down on the rock after his leap (170), goes down the slope with the rope in his hands (71), reaches into the hole in the wall on one knee (151)
_o170=(104.2,65.8); _l170=(147.1,54.85)
FIX[170,'low'].update({**nums('side9.2',{10:23,11:24,12:25,13:26,14:27,15:28,16:28,17:29,18:29,19:29,20:29},{10:(80.7,84.6),11:(83.,79.),12:(86.,73.2),13:(89.5,68.5),14:(93.,65.5),15:(96.,64.),16:(98.3,63.5),18:(101.4,64.),20:(103.6,65.2)},True),
 **nums('side54.0',{21:0,22:3,23:5,24:8,25:12,26:16,27:20,28:24},_o170,True),**nums('side9.1',{29:40,30:31,31:26,32:23,33:20,34:17,35:14},{29:_l170,30:(148.,54.4),33:(151.,52.9),34:(151.5,52.4),35:(150.5,51.5)},True)})
FIX[71,'low'].update({**nums('slant23.0',{12:44,13:41,14:38,15:35,16:32,17:30},_x71,True),**nums('slant54.1',{18:5,19:10,20:15,21:20,22:25,23:29},{18:(101.,119.5),19:(101.4,121.5),20:(101.8,123.5),21:(102.2,125.5),22:(102.6,127.5),23:(103.,129.5)},True),
 **nums('slant23.0',{24:30,25:28,26:26,27:24,28:22,29:20,30:18,31:17,32:16,33:14,34:12,35:10,36:8},_y71,True)})
FIX[151,'low']=nums('back54.2',{0:0,1:5,2:8,3:10,4:11,5:13,**ramp(6,39,15,50)},{0:(74.3,143.3),2:(71.,144.6),4:(68.5,146.)},True,spin=5.)
for i_ in range(5): FIX[151,'low'][i_]=FIX[151,'low'][i_][:5]+({'spin':1.*i_},)
_p151={6:14,7:16,8:18,9:21,10:24,11:26,12:28,13:30,14:31,15:32,16:33,17:34,18:35,19:36,20:37,21:39,22:40,23:41,24:41,25:40,26:40,27:39,28:37,29:36,30:35,31:34,32:33,33:32,34:31,35:29,36:27,37:24,38:20,39:16}
for i_,n_ in _p151.items(): FIX[151,'low'][i_]=FIX[151,'low'][6][:1]+(n_,)+FIX[151,'low'][6][2:]
# ---- films 55 and 56: he goes down to the crystals, gets up, turns round with them (once towards us, once with his back to us as in 1995) and runs; Low gets up from the edge of the hole (34)
FIX[126,'brink'].update({**nums('slant55.0',{36:2,37:5,38:8,39:11,40:13,41:15,42:17,43:19,44:21,45:23,46:25},{36:(160.,82.),37:(161.,83.5),38:(162.,85.),39:(163.,86.3),40:(164.,87.3),41:(165.,88.)},True,**_r126),
 55:('slant44.1',34,True,165.,88.,_r126),56:('slant56.1',0,True,165.,88.,_r126),57:('slant56.1',27,True,165.,88.,_r126),58:('slant44.2',5,False,152.,85.5,_r126),59:('slant44.2',8,False,133.,84.,_r126),60:('slant44.1',40,False,133.,84.,_r126),
 61:('slant56.1',0,False,133.,84.,_r126),62:('slant56.1',27,False,133.,84.,_r126),63:('slant44.2',5,True,123.,82.5,_r126),64:('slant44.2',7,True,134.,79.,_r126),65:('slant44.2',9,True,147.,75.5,_r126)})
FIX[34,'low'].update(nums('slant55.0',{121:5,122:10,123:15,124:21,125:28},{121:(82.6,28.3),122:(82.6,28.5),123:(82.6,28.8),124:(82.6,29.1),125:(82.6,29.5)},True))

# ---- 71: he picks the rope up and gets up with it, no faster than a man can
FIX[71,'low'].update({**nums('slant2.1',{80:24,81:32,82:42,83:52},(),True),84:('slant23.0',34,True,100.7,117.7)})

# 77: from the turned film into the one from the side, lying exactly on it
_a77,_b77=('side27.1',3,False,-41.,62.7,{'spin':8}),FIX[77,'low'][60]; FIX[77,'low'][58]=_a77; FIX[77,'low'][59]=('side27.1',6,False,round((_a77[3]+_b77[3])/2,2),round((_a77[4]+_b77[4])/2,2),{'spin':7})

for i_,n_ in {18:4,19:9,20:13,21:18,22:22,23:26}.items(): FIX[71,'low'][i_]=FIX[71,'low'][i_][:1]+(n_,)+FIX[71,'low'][i_][2:]

# ---- 1 January: seen in the recordings of all scenes
import os
def still(c,who,I,x,y):
    "his boots stay where they are: the same place in all of these pictures"
    from acttakes import OUT,SHORT; import numpy as np_; s_={'low':'low','brink':'brink','maggie':'mag'}[who]
    for i in I:
        q=FIX[c,who][i]; f=OUT+'%s_%s.npz'%(s_,q[0]); n=min(q[1],len(np_.load(f)['new'])-1) if os.path.exists(f) else q[1]; FIX[c,who][i]=(q[0],n,q[2],x,y)+tuple(h for h in q[3:] if isinstance(h,dict))
# 71: he went down by eight lines and up again while he picked the chain up
still(71,'low',range(73,84),100.7,117.7); still(71,'low',range(37,55),103.,130.3)
# 69: Brink sank into the ground while he stood up
still(69,'brink',range(0,7),2.,.7); still(69,'brink',(21,),2.,.7); still(69,'brink',range(7,20),2.,.7)
# 53: he bends down
still(53,'brink',range(1,17),-97.8,12.8)
# 212: he has landed
still(212,'low',range(5,12),-1.5,1.8)
FIX[214,'low'].update({i:('walk_side',12,False,83.,185.,{'rim':lambda u:-4000.}) for i in range(74,86)}) # he has gone through the glass, and nothing of him is seen: but the rings on it are still his
FIX[212,'low'][4]=FIX[212,'low'][5]; gone(212,(4,5)) # the last of the light is he himself: the smoke of 1995 had his shape and stood beside him
# 178: he takes the shovel first and steps up then
still(178,'low',range(3,10),-1.4,2.8); still(178,'low',(10,),-.6,1.8); still(178,'low',(11,),.3,.3)
# 305: Brink trembled by two lines whenever he lay down and got up
still(305,'brink',range(1,8),172.3,138.6)
# 230: the strip of the two men in the gap of the door was that of 1995; and Brink stands where his face can be seen
gone(230,(1,2,3,4),lambda q,x,y:(x<-104)|((q[...,0]>165)&(q[...,1]>85)&(q[...,2]>60)))
for i_,x_ in zip(range(23,29),(-99.2,-99.9,-100.6,-101.2,-101.8,-102.3)): FIX[230,'brink'][i_]=FIX[230,'brink'][i_][:3]+(x_,)+FIX[230,'brink'][i_][4:]
# 71: he hooks the chain up. His hand is on the chain, close under its end; he turns with one small step, and turns back before he takes the coil in both hands again
still(71,'low',range(93,107),100.7,117.7)
_hook=(109.1,117.5); FIX[71,'low'].update({107:('walk_side',12,True,103.,117.2),**nums('back40.1',{108:0,109:2,110:4,111:4,112:4,113:4,114:4,115:2,116:0},_hook),117:('walk_side',12,False,106.,117.3),118:(S,0,True,100.7,117.7),119:('slant23.0',54,True,100.7,117.7)})
# 77: he swims once round so that he comes out of it where the turning film ends; and goes over into the one from the side while he is still slow
FIX[77,'low'].update({**swims(77,'low','side27.1',{27:(1,62,35,.29,0),30:(9,53,40,.34,0),33:(20,40,46,.42,0),36:(31,25,47,.46,0),38:(36,18.6,47.8,.475,0)}),
 **swims(77,'low','slant27.1',{50:(28,-10,44,.66,0),52:(40,-14,42.6,.69,0),54:(52,-17.5,37.5,.73,0),56:(58,-22,34.5,.76,0)})})
_c77=FIX[77,'low'][56]; _a77=(_c77[3]-29.4,_c77[4]-6.3); _b77=FIX[77,'low'][60][3:5]
for i_,n_,t_,w_ in ((57,3,0.,8),(58,4,.25,8),(59,6,.58,7)): FIX[77,'low'][i_]=('side27.1',n_,False,round(_a77[0]+(_b77[0]-_a77[0])*t_,2),round(_a77[1]+(_b77[1]-_a77[1])*t_,2),{'spin':w_})
# 98: he reaches for the wall; drawing 2 of the film has its hand again (hand.py)

# ---- and after the simulation
# 126: the turn ends where the run begins, and the run has room for its steps
FIX[126,'brink'].update({58:('slant44.2',5,False,163.,86.5,_r126),59:('slant44.2',8,False,146.,85.,_r126),60:('slant44.1',40,False,131.,84.,_r126),61:('slant56.1',0,False,131.,84.,_r126),62:('slant56.1',27,False,131.,84.,_r126),
 63:('slant44.2',5,True,131.,83.,_r126),64:('slant44.2',7,True,138.,79.5,_r126),65:('slant44.2',9,True,148.,75.5,_r126)})
# 174: with the bone backwards: he sets out and stops with both feet on the ground
FIX[174,'low'].update({i_:('slant28.1',n_)+FIX[174,'low'][i_][2:] for i_,n_ in zip(range(19,30),(98,96,93,91,88,86,84,81,79,76,74))})

# ---- found while recording 103 to 210
# 178_9: he turns round once, and not by way of standing to the left
FIX[178,'low'][155]=(S,0,True,-34.,-34.)
# 158: he stands in the niche behind the stones and the root, and not on them: his head is where that of 1995 is, and they hide the rest
def _niche(x): return np.interp(x,(14.,17.,20.,42.5,50.,55.,60.),(30.,25.,12.5,2.5,-14.,-25.,-30.))
HOLE.pop((158,'low'),None)
for i_,q_ in list(FIX[158,'low'].items()): FIX[158,'low'][i_]=q_[:3]+(38.,44.5,{'rim':_niche})
FIX[158,'low'].update({i_:('slant2.1',n_,False,38.,44.5,{'rim':_niche}) for i_,n_ in {48:6,49:8,50:10,51:12,52:11,53:10,54:9,55:8,56:7,57:5,58:3}.items()})
# ---- seen from 119 on
# 262, 263: he crouches where he stands, and only the jump takes him down
for c_ in (262,263):
    FIX[c_,'low'].update({i:(S,0,True,115.8,139.7) for i in (0,1)})
    FIX[c_,'low'].update({2:('side8.0',3,True,115.8,139.7),3:('side8.0',4,True,115.8,139.7),4:('side8.0',6,True,115.4,139.9),5:('side8.0',8,True,111.5,143.),6:('side8.0',9,True,107.5,149.),7:('side8.0',10,True,103.,156.5),8:('side8.0',12,True,98.5,165.5),9:('side8.0',13,True,95.5,171.2),
        10:('side8.0',14,True,95.5,171.2),11:('side8.0',30,True,95.5,171.2),12:('side8.0',33,True,95.5,171.2),13:(S,0,True,94.2,170.6),14:(S,0,True,94.2,170.6),15:(S,0,True,94.2,170.6)})
# 203: behind the block the ground lies lower: that is where he stands when the scene is over (171, 105)
FIX[203,'low'].update({9:(S,0,False,166.,99.5,{'rim':_block}),**nums('front7.0',{**ramp(10,14,2,8),**{i:8 for i in range(15,22)},**ramp(22,28,7,0)},{10:(165.,101.5),11:(164.4,103.2),12:(164.,104.4),13:(164.,105.),21:(164.,105.),28:(171.,105.)},False,rim=_block),29:(S,0,False,171.,105.,{'rim':_block})})
# 307: down and up again take the time that they took in the film
FIX[307,'brink'].update({i:(FIX[307,'brink'][i][0],n,False)+tuple(FIX[307,'brink'][i][3:]) for i,n in {1:2,2:3,3:5,4:6,5:8,6:12}.items()})
# 126: film 57: on his knee over Low he lifts his fist high and brings it down, as in 1995; and all the time the ground is where it is later on
_b57={i:(150.+8.5*min(1.,max(0.,(i-9)/7.)),88.) for i in range(9,36)}
FIX[126,'brink'].update({i:('slant57.0',n,True)+_b57[i]+(_r126,) for i,n in {9:4,10:8,11:12,12:16,13:19,14:20,15:22,16:26,17:32,18:38,19:44,20:48,21:51,22:54,23:57,24:60}.items()})
FIX[126,'brink'].update({i:FIX[126,'brink'][i][:3]+_b57[i]+(_r126,) for i in range(25,36)})
FIX[126,'brink'].update({i:FIX[126,'brink'][i][:3]+(x,y,_r126) for i,x,y in ((5,125.,80.),(6,131.,81.5),(7,137.5,83.5),(8,144.,86.),(36,160.,88.),(37,161.,88.),(38,162.,88.),(39,163.,88.),(40,164.,88.))})
# 67: when he has come to himself he sits with his knees drawn up, as in 1995, and gets up from there
FIX[67,'brink'].update(nums('slant3.1',{**seq(0,44,42,40,38,36,34,33,32,31,30,29,28,27,26,25,24,23,22,22),**seq(19,22,21,20,19,18,17,16,15,14,13,12,11,10,9,8,7,6,5,4,2,0)},(169.7,130.7),True))
# 126: he runs one whole turn of the cycle and comes to stand on the foot that is in front
FIX[126,'brink'].update({58:('slant44.2',5,False,165.,87.,_r126),59:('slant44.2',12,False,121.,84.3,_r126),60:('slant44.1',40,False,131.,84.,_r126)})
# 201: he kicks from where he stands; 214: he works at the gate without going to and fro; 204: on his knee he stays where he is; 170, 171: nobody glides before he leaps
still(201,'low',range(3,20),.9,2.8)
still(214,'low',range(36,55),159.4,186.8)
still(204,'low',range(42,61),197.4,93.6)
still(170,'low',range(2,10),89.5,92.4); still(171,'low',range(2,10),89.5,92.4)
FIX[170,'low'].update({i:FIX[170,'low'][i][:3]+(x,y)+tuple(h for h in FIX[170,'low'][i][3:] if isinstance(h,dict) and 'by' not in h) for i,x,y in ((10,89.5,86.5),(11,89.3,80.),(12,90.,73.8),(13,91.6,68.8))})
FIX[171,'low'].update({i:FIX[171,'low'][i][:3]+(x,y) for i,x,y in ((10,89.6,85.),(11,90.,75.),(12,91.8,68.4),(13,95.6,64.))})
# 124: his front foot stays where it is while he pushes
FIX[124,'low'].update({**{i:(S,0,False,267.6,80.4) for i in (0,1,2)},**{i:FIX[124,'low'][i][:3]+(269.,80.4) for i in range(3,15)},15:FIX[124,'low'][15][:3]+(266.5,79.2),**{i:(S,0,False,265.,78.5) for i in range(16,24)}})
# 262: she, too, leaps from where she stands and stays where she lands
_m262={**{i:(170.8,144.3) for i in range(7)},7:(170.5,144.6),8:(170.2,146.5),9:(169.2,160.),10:(168.4,170.5),**{i:(168.,172.3) for i in range(11,16)},16:(168.,174.5),**{i:(167.6,176.5) for i in range(17,23)}}
FIX[262,'maggie'].update({i:tuple(FIX[262,'maggie'][i][:3])+_m262[i] for i in _m262 if FIX[262,'maggie'].get(i)})
# 77: when he lies down on the water he is where he was: no leap ahead
for i_,d_ in {57:16.,58:13.,59:11.,60:8.,61:6.,62:4.,63:2.}.items(): q_=FIX[77,'low'][i_]; FIX[77,'low'][i_]=q_[:3]+(round(q_[3]+d_,2),)+q_[4:]
# 71: he bends down to the cable and gets up with it the same way; the cable hangs from the hand that is seen, see RemasterRope. And when he has laid its end down he gets up with empty hands
FIX[71,'low'].update({**nums('slant2.1',{73:2,74:6,75:10,76:11,77:12,78:12,79:12,80:11,81:8,82:6,83:3},(100.7,117.7),True),84:('slant23.0',52,True,100.7,117.7),
 **nums('slant2.1',{48:18,49:17,50:15,51:12,52:9,53:5,54:2},(103.,130.3),True),109:('back40.1',1,False,109.1,117.5)})
# 230: of the two men in the gap nothing is seen before they are there, and the door keeps its light spots
GONE.pop((230,0),None); gone(230,range(1,6),lambda q,x,y:(x<-104)|((x<-94)&(q[...,0]>165)&(q[...,1]>85)&(q[...,2]>60)))
# 230: both are there behind the door before it gives way, so that they are seen at once
for p_ in ('low','brink'): FIX[230,p_].update({i:tuple(FIX[230,p_][5][:5])+({'rim':lambda u:-4000.},) for i in (1,2,3,4)})
