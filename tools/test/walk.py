"the whole story, one step after the other: walk.py [first step] [last step]"
from play import *
W={}
def step(f): W[f.__name__]=f; return f
def call(G,who):
    "with the handheld computer"
    for t in range(5):
        if G.idle()['room']!=79: G.hold(40); G.until(lambda:G.snap()['room']==79,8,'computer'); G.idle()
        if G.thing(who)['state']==0: G.click(539); G.until(lambda:G.thing(who)['state']==1,5,'calls')
        G.click(who)
        if G.until(G.talking,20,'conversation'): return G.idle()
def putaway(G):
    for i in range(6):
        q=G.idle()
        if q['room']!=79: return q
        if G.talking(): G.bye()
        else: G.click(536); G.until(lambda:G.snap()['room']!=79,5,'away')
@step
def pig(G):
    call(G,543); G.topic(nr=45); G.until(lambda:not G.talking(),20); putaway(G); G.idle(); G.click(44); G.until(lambda:G.thing(42)['state']==1,20,'pig')
def take(G,*L):
    for o in L:
        for t in range(3):
            if G.has(o): break
            if G.snap()['held']: G.drop()
            G.click(o); G.until(lambda:G.has(o),6,f'taking {o}')
def reach(G,o,item,n=5):
    "clicks a thing until another one is in the bag"
    for t in range(n):
        if G.has(item): return True
        if G.snap()['held']: G.drop()
        G.click(o); G.until(lambda:G.has(item),2.5,f'{item} from {o}')
@step
def tools(G):
    G.goto(4)
    for t in range(3):
        if G.snap()['room']!=17: G.click(58); G.until(lambda:G.snap()['room']==17,4,'inside')
    take(G,137,140,142,143); G.drop(); G.click(145); G.until(lambda:G.snap()['room']!=17,10,'out of the Pig')
@step
def alpha(G): G.goto(5); G.use(140,63); G.idle(); G.use(142,63)
@step
def beta(G): G.goto(6); G.use(137,69); G.idle(); G.use(143,68)
@step
def arm(G):
    G.goto(5); G.use(43,63) or G.use(43,142); G.goto(6); G.use(43,68) or G.use(43,143)
@step
def blast(G):
    G.goto(2); G.to(20,100); call(G,544); G.topic(nr=144); G.until(lambda:G.snap()['room'] in (8,10),60,'inside'); G.idle()
@step
def plates(G):
    G.goto(10)
    for o in (84,91,93): G.use(140,o)
    for o in (85,86,89,84): G.click(o)
@step
def core(G):
    G.goto(12); take(G,106,107,108,109); G.drop(); G.click(105); G.until(lambda:G.snap()['room']==14,8,'pedestal')
    for item,place in ((106,900),(109,901),(108,902),(107,903)): G.use(item,place)
    G.until(lambda:G.snap()['room']==15 and G.snap()['ctl'],90,'the other world'); G.idle()
@step
def wire(G): G.goto(19); G.click(152); take(G,153,156)
@step
def device(G):
    G.goto(19)
    for t in range(3):
        if G.has(155): break
        G.drop(); G.click(154); take(G,155)
@step
def grave(G): G.goto(20); G.use(137,163); take(G,164,159)
@step
def mound(G): G.goto(21); G.use(155,169); G.idle(); G.use(137,169); G.idle(); G.click(169); G.until(lambda:G.has(168),20,'bracelet')
@step
def hole(G): G.goto(15); G.use(137,121); G.idle()
ROBOT=dict(purple=799,green=800,blue=797,yellow=798,red=802,clear=803)
def robot(G,*L):
    G.goto(27); G.drop(); G.click(232); G.until(lambda:G.snap()['room']==107,8,'panel'); G.click(803)
    for n,c in L:
        for i in range(n): G.click(ROBOT[c])
    G.click(804); G.until(lambda:G.snap()['room']==27,8,'back'); G.click(233); G.idle()
@step
def lens(G): robot(G,(5,'purple'),(2,'yellow'),(1,'red'))
@step
def power(G): robot(G,(5,'purple'),(4,'blue'),(1,'red'))
@step
def blue(G): G.goto(27); reach(G,236,231)
@step
def purple(G): G.goto(23); take(G,182,192)
def rod(G,o):
    "looks at the symbols of a rod and puts it away"
    G.look(o)
    if G.snap()['room']==50: G.cmd('at 100 100'); G.until(lambda:G.snap()['room']!=50,5,'rod away')
    G.idle()
def code(G,panel,room,buttons,want,dial,leave):
    "the four symbols of a lock"
    q=G.idle(); a=q['room']; G.drop(); G.click(panel)
    if not G.until(lambda:G.snap()['room']==room,8,'lock'): return
    for i in range(4):
        for t in range(16):
            if G.vars(want+i)==G.vars(dial+i): break
            G.click(buttons[i])
    if G.snap()['room']==room: G.click(leave)
    G.until(lambda:G.snap()['room']!=room,8,'leaving the lock'); G.idle()
@step
def mudoor(G): G.goto(23); rod(G,182); code(G,178,96,(706,707,708,709),337,449,703)
@step
def museum(G): G.goto(34); G.idle()
@step
def crystals(G): G.goto(34); take(G,265); G.idle()
@step
def redrod(G): G.goto(34); take(G,264); G.drop(); G.click(263); G.idle(); take(G,263)
@step
def brink(G): G.goto(23); G.use(661,186); G.idle()
@step
def tombdoor(G): G.goto(23); rod(G,264); code(G,181,99,(754,755,756,757),360,445,751)

@step
def weakdoor(G): G.goto(29); G.use(159,244); G.idle()
@step
def canister(G): G.goto(82); take(G,559); G.drop(); G.click(560); G.idle()
TARGET=dict(zip(range(6,19),(289,290,291,292,293,294,295,296,310,311,312,313,314)))
def bones(G):
    "the skeleton of the turtle"
    import random
    T=G.xy(*TARGET.values()); P={a:T[o][:2] for a,o in TARGET.items()}
    for n in range(400):
        h=G.vars(205)
        if not h:
            A=G.xy(*TARGET); todo=[a for a in TARGET if A[a][:2]!=P[a] or A[a][2]!=180]
            if n%20==0: print('  bones to do',len(todo),G.bits(129),G.vars(441))
            if not todo or G.bits(129): return True
            a=random.choice(todo); x,y=A[a][:2]; G.cmd(f'at {x+random.randint(-9,9)} {y+random.randint(-14,4)}'); time.sleep(.12); continue
        for r in range(5):
            x,y,d=G.xy(h)[h]
            if d==180: break
            G.cmd(f'rat {min(300,max(20,x))} {min(180,max(20,y-50))}'); time.sleep(.15)
        G.cmd(f'at {P[h][0]} {P[h][1]}'); time.sleep(.15)
    return False
@step
def turtle(G):
    G.goto(30); G.look(879); G.idle()
    if G.snap()['room']==71: G.cmd('at 160 100'); G.until(lambda:G.snap()['room']!=71,8,'fossil')
    G.goto(32); G.drop(); G.click(256); G.until(lambda:G.snap()['room']==36,10,'bones'); bones(G)

def leave(G,room,x=8,y=100):
    "out of a picture that fills the screen"
    for t in range(5):
        if G.snap()['room']!=room: return
        G.cmd(f'at {x} {y}'); G.until(lambda:G.snap()['room']!=room,2,'leaving')
@step
def bait(G): leave(G,36); G.goto(32); G.use(559,257); G.idle(); G.use(661,257); G.idle(120)
@step
def swim(G): G.goto(24); G.idle(); take(G,213,212)
@step
def plandoor(G): G.goto(23); rod(G,213); code(G,184,98,(738,739,740,741),349,453,735)

@step
def chasm(G):
    G.goto(62); G.idle()
    for t in range(12):
        if G.idle()['room']!=62: G.goto(62)
        if G.snap()['ego'][0]>120 and G.thing(434)['state']==1 and G.thing(433)['cls']&0x80000000: break
        G.cmd('click 433'); G.until(lambda:G.snap()['ego'][0]>125 and G.snap()['ctl'],6,'the other side')
    for t in range(4):
        G.goto(62); G.use(137,434); G.idle()
        if G.thing(435)['state']==1: break

def bridge(G,room,device,lens,inside,switch,light):
    "the light bridge: hold the switch, turn the lens if nothing happens"
    for t in range(5):
        G.goto(room); G.drop(); G.click(device); 
        if not G.until(lambda:G.snap()['room']==inside,8,'device'): continue
        G.cmd(f'press {switch}'); t0=time.time()
        while time.time()-t0<8 and G.snap()['room']==inside and not G.snap()['film']: time.sleep(.1)
        G.cmd('release'); G.idle(); leave(G,inside); G.idle()
        if not G.thing(light)['cls']&0x80000000: return True
        G.click(lens); G.idle()
    return False
@step
def planbridge(G): bridge(G,61,425,426,69,483,427)
@step
def bluerod(G): G.goto(64); take(G,855)

@step
def trap(G):
    G.goto(68); G.idle(); take(G,465); G.drop()
    take(G,473)
    if not G.has(473): G.click(476); G.idle()
    take(G,474); G.use(474,475); G.idle(); G.drop(); G.click(466); G.idle(); G.click(481); G.idle()
    if G.snap()['ego'][0]==0 or True: G.click(475); G.idle()
    G.use(465,477); G.idle(); G.use(473,477); G.idle()
    for t in range(12):
        if G.bits(85): break
        G.drop(); G.to(400,125)
        if not G.vars(203): G.click(471); G.idle()
        t0=time.time()
        while time.time()-t0<40 and G.vars(203) and not G.vars(205)>70: G.snap(); time.sleep(.05)
        if G.vars(205)>70: G.cmd('walk 3 445 125'); G.until(lambda:G.bits(85),10,'the thief')
        G.idle()

@step
def collar(G): G.goto(68); G.use(168,472); G.idle(); G.click(477); G.idle()
@step
def cave(G):
    G.goto(68)
    if G.snap()['room']!=63: G.use(137,468); G.idle()
    if G.snap()['room']!=63: G.click(468); G.idle()
    for t in range(4):
        if G.snap()['room']!=63: break
        G.use(155,438); G.idle(); G.use(137,438); G.idle(); G.drop(); reach(G,438,439,2)
        if G.has(439): break
@step
def panel(G):
    G.goto(68); G.use(439,469); G.idle(); G.drop(); G.click(470); G.idle()
    for t in range(4):
        if G.thing(467)['state']==0: break
        G.click(469); G.idle()
@step
def dome(G): G.goto(65); take(G,447,452,449)

@step
def eclipse(G):
    G.goto(65)
    for t in range(4):
        G.use(449,448); G.until(lambda:G.snap()['room']==67,10,'the sky'); G.idle()
        for item,x,y in ((449,227,58),(455,208,74),(449,227,58),(455,208,74)):
            if G.bits(94): break
            G.hold(item); G.cmd(f'at {x} {y}'); G.until(lambda:G.bits(94),8,'moon'); G.idle()
        if G.bits(94): break
    G.idle(); dooropen(G)
def dooropen(G):
    "out of the dome: the button on the wall"
    if G.idle()['room']==65: G.drop(); G.click(450); G.idle()
@step
def control(G):
    dooropen(G); G.goto(26); G.idle(); G.use(855,222); G.idle()

@step
def tram(G):
    if G.snap()['room']!=100: G.goto(26); G.drop(); G.click(222); G.until(lambda:G.snap()['room']==100,8,'crystals')
    G.idle(); G.drop(); G.click(773); G.idle()
    for a,x,base,arr in ((6,229,157,395),(7,262,147,396),(8,296,152,397)):
        k=G.vars(417); want=G.arr(arr,k,k)[-1]; X=G.xy(a)[a]; G.cmd(f'pressat {x} {X[1]-3}'); time.sleep(.2)
        for y in range(X[1]-3,base-want,-6): G.cmd(f'to {x} {y}'); time.sleep(.03)
        G.cmd(f'to {x} {base-want}'); time.sleep(.25); G.cmd('release'); time.sleep(.2); print('   slider',a,'wanted',want,'is',G.vars(392,393,394),'tip',G.vars(418))
    G.idle(); G.click(768); G.until(lambda:G.snap()['room']!=100,8,'away')

@step
def stone(G):
    G.goto(55); G.use(137,387); G.idle(); G.drop()
    if G.snap()['room']!=58: G.goto(58)
    G.idle()
@step
def tomblight(G): G.goto(58); G.use(231,403); G.idle()
@step
def tombbridge(G): bridge(G,56,392,395,59,410,394)
@step
def mappanel(G):
    G.goto(23); G.use(159,179); G.idle(); G.use(153,179); G.idle(); G.drop(); G.click(211); G.idle(); G.click(187); G.idle()
@step
def mapdoor(G): G.goto(23); rod(G,447); code(G,179,97,(722,723,724,725),344,457,719)
@step
def mapbridge(G): bridge(G,49,369,368,51,371,367)
@step
def mubridge(G): bridge(G,31,250,253,35,275,252)

BRIDGES={31:(250,253,35,275,252,922),49:(369,368,51,371,367,925),56:(392,395,59,410,394,924),61:(425,426,69,483,427,923)}
@step
def prisms(G):
    for r,b in BRIDGES.items():
        if G.thing(b[4])['cls']&0x80000000: break
    print('  the last bridge is in',r)
    G.goto(r); G.drop()
    for t in range(3):
        if G.snap()['room']!=85: G.click(b[5]); G.until(lambda:G.snap()['room']==85,4,'prisms')
    G.idle()
    lit=lambda:[G.thing(o)['state']>4 for o in (571,572,573)]
    for o,n in ((570,3),(577,3),(575,1),(574,3)):
        for k in range(n): G.click(o)
    for k in range(8):
        if all(lit()): break
        G.click(574)
    print('  red green blue',lit(),'after',k,'more')
    bridge(G,r,*b[:5])
@step
def maproom(G): G.goto(48); G.idle(); code(G,364,40,(325,326,327,328),360,461,333)

def eclipse_again(G):
    dooropen(G); G.goto(65)
    for t in range(4):
        G.use(449,448); G.until(lambda:G.snap()['room']==67,10,'the sky'); G.idle()
        for item,x,y in ((449,120,100),(449,227,58),(455,208,74),(449,227,58),(455,208,74)):
            if G.snap()['room']!=67: break
            G.hold(item); G.cmd(f'at {x} {y}'); G.until(lambda:G.snap()['room']!=67,6,'moon'); G.idle()
        if G.snap()['room']!=67: break
    G.idle(); G.goto(65); dooropen(G)
@step
def shutter(G):
    if not G.has(473):
        G.goto(68); G.drop()
        for o in (473,476,477): 
            if not G.has(473): G.click(o); G.idle()
    G.goto(58); G.idle()
    for x,y in ((108,184),(140,170),(100,175),(120,186),(90,180)):
        if not G.thing(400)['cls']&0x80000000: break
        G.to(x,y)
    G.use(473,400); G.idle(); G.goto(55); G.drop(); G.click(388); G.idle()
@step
def statue(G):
    eclipse_again(G); G.goto(58); G.idle(); G.drop(); G.click(408); G.idle(); G.click(402); G.idle(); G.idle()
@step
def guards(G):
    if G.snap()['room']!=88: G.goto(58); G.click(402); G.idle()
    G.use(661,585); G.idle()
    if not G.bits(95): G.use(661,586); G.idle()
@step
def inner(G): G.use(156,588); G.idle()
@step
def pyramid(G):
    G.goto(89); G.idle(); G.use(156,590); G.idle()
    if G.snap()['room']!=46: G.goto(46)
    G.idle(); 
    if not G.bits(96): G.use(156,888); G.idle(); G.use(661,889); G.idle()
    G.until(G.talking,20,'the Creator'); G.askall(); G.bye(); G.idle()

def talk(G,who):
    "a conversation with somebody in the place"
    for t in range(4):
        G.idle(); G.drop()
        if 'none' in G.cmd(f'click {who}'): x,y,_=G.xy(who)[who]; G.to(x,y+4); G.cmd(f'click {who}')
        if G.until(G.talking,12,f'talk with {who}'): G.idle(); return True
@step
def stash(G):
    G.goto(105); G.idle()
    for t in range(3):
        if G.bits(111): break
        G.goto(57); G.idle(); G.use(139,398); G.idle(); G.drop(); G.goto(105); G.idle(); G.click(789); G.idle()
        if G.talking(): G.askall(); G.bye()
        G.idle()

def pass_(G):
    G.goto(44); talk(G,5); G.topic(nr=353); G.until(lambda:not G.talking(),20,'end of the talk'); G.idle(); G.goto(41); G.idle()
pass_.__name__='pass'; step(pass_)
@step
def rock(G):
    G.goto(43); G.idle()
    for t in range(4):
        if G.thing(357)['state']>=1: break
        G.click(349); G.idle()
@step
def monster(G):
    G.goto(44); G.idle(); talk(G,5); print('  topics',G.snap()['list'])
    for t in (348,957,350,357):
        if t in G.snap()['list']: G.topic(nr=t); G.until(lambda:not G.talking(),20,'end of the talk'); break
    G.idle()

@step
def tablet(G):
    G.idle(); talk(G,4) if G.xy(4)[4][0]>0 and 4 in [a[0] for a in G.snap()['actors']] else call(G,541)
    print('  topics',G.snap()['list']); G.topic(nr=266); G.idle(); G.askall(); G.bye(); putaway(G)
@step
def island(G):
    G.goto(11); G.idle(); G.click(96); G.idle(); talk(G,4); print('  topics',G.snap()['list']); G.topic(nr=266); G.idle(); G.bye(); G.idle()
@step
def plate4(G):
    if G.snap()['room']!=3: G.goto(3)
    take(G,52)

@step
def hand(G): G.goto(64); G.use(164,445); G.idle()
@step
def alcove(G):
    G.idle() # after the hand the story opens the alcove itself, and Low does not leave it before all four plates are in
    if G.snap()['room']!=90: G.goto(23); G.drop(); G.click(180); G.until(lambda:G.snap()['room']==90,8,'alcove'); G.idle()
    free=[593,594,595,597]
    for item in (52,192,212,452):
        for o in list(free):
            if not G.has(item): break
            G.use(item,o); G.idle()
            if not G.has(item): free.remove(o)
    G.idle()
@step
def lab(G):
    G.goto(73); G.idle(); G.drop(); G.click(500); G.idle(); G.click(911); G.until(lambda:G.snap()['room']==74,8,'console'); G.click(908); G.idle(); G.goto(73)
@step
def labbridge(G):
    G.goto(75); G.idle(); G.drop(); G.click(512); G.idle(); bridge(G,75,510,980,76,514,511)
def crystalbag(G):
    if not G.has(661): G.goto(82); G.drop(); G.click(560); G.idle()
@step
def creator(G):
    crystalbag(G); G.goto(89); G.idle(); G.use(156,590); G.idle()
    if G.snap()['room']!=46: G.goto(46)
    G.idle(); G.use(156,888); G.idle(); G.use(661,889); G.idle(); G.until(G.talking,20,'the Creator')
    for t in range(6):
        if G.thing(891)['state'] or G.has(891): break
        print('  topics',G.snap()['list']); G.askall()
    G.bye(); G.idle(); take(G,891)

@step
def mapcode(G): G.goto(48); G.idle(); rod(G,891); code(G,364,40,(325,326,327,328),364,461,333)
@step
def eyepart(G): G.goto(22); G.idle(); reach(G,171,171)
@step
def console(G):
    G.goto(73); G.drop(); G.click(911); G.until(lambda:G.snap()['room']==74,8,'console'); G.use(171,908); G.idle(); G.goto(73); G.idle(); talk(G,4); print('  topics',G.snap()['list']); G.topic(nr=499); G.idle(); G.bye(); G.idle()
@step
def relic(G):
    G.goto(73); G.drop(); G.click(911); G.until(lambda:G.snap()['room']==74,8,'console'); reach(G,908,171)
    G.goto(105); G.idle(); x,y,_=G.xy(5)[5]; G.to(x+30,y+4); G.use(171,5); G.idle(); print('  slot',G.thing(791),G.thing(792)); G.use(171,791); G.idle(); G.drop()
    for o in (792,791):
        G.click(o); G.idle(); G.drop()
@step
def machine(G):
    G.goto(73); G.drop(); G.click(911); G.until(lambda:G.snap()['room']==74,8,'console')
    G.use(171,908); G.idle(); G.use(661,909); G.idle(); G.use(661,910); G.idle(); G.goto(73); G.idle(); talk(G,4); G.topic(nr=499); G.idle(); G.bye(); G.idle()

@step
def dog(G):
    for t in range(4):
        if G.bits(236): break
        G.goto(75); G.idle()
        if G.thing(511)['cls']&0x80000000: bridge(G,75,510,980,76,514,511)
        G.cmd('speed 2'); G.drop(); G.click(511,wait=False); G.until(lambda:G.snap()['room']!=75,15,'on the bridge')
        G.until(lambda:G.snap()['room']==75 and G.snap()['ctl'],60,'back from the bridge'); G.click(510,wait=False); G.until(lambda:G.snap()['room']==76,12,'device'); G.cmd('press 514'); time.sleep(.6); G.cmd('release'); G.until(lambda:G.bits(236),25,'the guard')
        G.cmd(f'speed {G.speed}'); G.idle(); leave(G,76)
@step
def eye(G):
    G.goto(75); G.idle(); bridge(G,75,510,980,76,514,511); G.goto(75); G.drop(); G.click(511); G.idle(); print('  in',G.snap()['room'])
    G.click(611); G.idle(); print('  in',G.snap()['room']); G.click(535); G.idle(200)

def begin(G):
    G.until(lambda:G.snap()['room']==2 and G.snap()['ctl'] and G.snap()['ego'][0]>0,60,'the first place'); time.sleep(.3); G.idle()
def run(G,names,save=True):
    for n in names:
        t=time.time(); G.say('STEP',n,'open:',G.steps()[:6])
        for k in range(3):
            W[n](G); q=G.idle(); S=G.steps(); ok=n not in S
            if ok: break
            G.say('  once more',n)
        G.say('  ->','done' if ok else 'NOT DONE',round(time.time()-t),'s  next:',S[:6],'bag',q['inv'])
        if not ok: return n
        if save: G.cmd(f'save {10+list(W).index(n)}'); time.sleep(.3)
if __name__=='__main__':
    A=sys.argv[1:]; N=list(W); G=Game(speed=10); G.cmd('speed 10')
    if G.pages() and A and A[0]!=N[0]: G.cmd('pick 1'); time.sleep(1.5); G.cmd('speed 10') # a new game first, a state can only be loaded into one
    if A and A[0] in N and N.index(A[0]): i=N.index(A[0]); G.cmd(f'load {10+i-1}'); time.sleep(1.5); G.idle()
    else: i=0; begin(G)
    j=N.index(A[1])+1 if len(A)>1 else len(N); r=run(G,N[i:j]); print('STOPPED AT',r) if r else print('ALL')
