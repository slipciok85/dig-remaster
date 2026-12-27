"a player who does anything at all: monkey.py seed minutes [slots from to]. Looks for crashes, for a game that no longer answers and for states without a way out"
import sys,os,random,time,re,subprocess,json
sys.path.insert(0,'/home/claude/run'); os.chdir('/home/claude/run')
import play
from play import Game,FASTN
seed=int(sys.argv[1]); mins=float(sys.argv[2]); lo,hi=(int(sys.argv[3]),int(sys.argv[4])) if len(sys.argv)>4 else (10,82)
class Slow(Game):
    def cmd(s,*l,wait=0): return super().cmd(*l,wait=max(wait,20*float(os.environ.get('SLOWER','1'))*2))
R=random.Random(seed); G=Slow(speed=int(os.environ.get('SPEED','8')),log='/tmp/monkey%s.log'%FASTN); EXE='dig-fast'+FASTN; WAIT=float(os.environ.get('SLOWER','1'))
def alive(): return subprocess.run(['pgrep','-x',EXE],capture_output=True).returncode==0
def snap():
    "None when it does not answer"
    for t in range(int(40*WAIT)):
        try:
            r=G.cmd('snap',wait=20*WAIT)
        except Exception as e: r=None
        if not alive(): print('GONE',flush=True); sys.exit(3)
        if r and 'SNAP {' in r:
            try: return json.loads(r[r.index('SNAP {')+5:].split('\n')[0])
            except ValueError: continue
        if r and 'PAGE {' in r: return menu()
        time.sleep(.25)
    print('NO ANSWER',flush=True); sys.exit(4)
def menu(depth=0):
    "somewhere in the menu: some lines at random, and out again"
    for t in range(R.randint(1,6)):
        q=G.pages()
        if not q: return snap()
        it=[(i,x) for i,x in enumerate(q['items']) if x[4] and not any(w in x[0] for w in ('Quit','New Game','Windows','Full screen','Fullscreen','Restart','Load Game','Continue','Delete','Credits','Controls','title'))]
        if not it or R.random()<.25: G.cmd('back'); time.sleep(.2*WAIT); continue
        i,x=R.choice(it); say('menu',x[0],x[1]); G.cmd(f'pick {i}'); time.sleep(.2*WAIT)
    for t in range(12):
        q=G.pages()
        if not q: break
        c=[i for i,x in enumerate(q['items']) if x[0]=='Continue']
        G.cmd(f'pick {c[0]}' if c else 'back'); time.sleep(.25*WAIT)
    return snap()
done=[]
def say(*a): t=' '.join(map(str,a)); done.append(t); print(time.strftime('%H:%M:%S'),t,file=G.log,flush=True)
t0=time.time(); n=0; stuck=0; last=None
print('begins',flush=True)
if G.pages(): G.cmd('pick 1'); time.sleep(2*WAIT)
G.cmd(f'speed {G.speed}'); since=99
while time.time()-t0<mins*60:
    n+=1; since+=1
    if since>R.randint(25,60): k=R.randint(lo,hi); say('load',k); G.cmd(f'load {k}'); time.sleep(1.2*WAIT); since=0; q=snap(); G.cmd(f'speed {G.speed}'); continue
    q=snap(); a=R.random()
    if not q['ctl']:
        stuck+=1
        if R.random()<.5 or stuck>6: G.cmd('skip')
        if q['verb']==118 and q['list']: x=R.choice(q['items'])[:2] if q['items'] else (160,190); G.cmd(f'at {x[0]+6} {x[1]+6}')
        if stuck>150: print('NO WAY OUT: room',q['room'],json.dumps(q)[:700],'\n   after',done[-12:],flush=True); since=999; stuck=0
        time.sleep(.12*WAIT); continue
    stuck=0; w=q['w']
    if a<.42: x,y=R.randint(3,316),R.randint(3,196); say('at',x,y,'room',q['room'],'held',q['held']); G.cmd(f'at {x} {y}')
    elif a<.52: x,y=R.randint(3,316),R.randint(3,196); say('rat',x,y,'room',q['room']); G.cmd(f'rat {x} {y}')
    elif a<.74 and q['inv']:
        o=R.choice(q['inv']); x,y=R.randint(3,316),R.randint(3,190); say('use',o,'at',x,y,'room',q['room'])
        try: G.hold(o); G.cmd(f'at {x} {y}')
        except Exception as e: say('  ',type(e).__name__)
    elif a<.78: x=R.randint(4,30),R.randint(172,196); say('bag'); G.cmd(f'at {x[0]} {x[1]}'); time.sleep(.3*WAIT); G.cmd(f'at {R.randint(30,290)} {R.randint(20,180)}')
    elif a<.83: say('esc'); G.cmd('key 27'); time.sleep(.5*WAIT); snap()
    elif a<.87: s=R.randint(0,2); say('style',s); G.cmd(f'style {s}')
    elif a<.90: say('save 95'); G.cmd('save 95'); time.sleep(.5*WAIT); say('load 95'); G.cmd('load 95'); time.sleep(1*WAIT)
    elif a<.93: s=R.choice((283,284,285,286,46,9,13,115,116,105,109,273,274,275,276)); say('key',s); G.cmd(f'key {s}'); time.sleep(.3*WAIT)
    elif a<.96: x,y=R.randint(3,316),R.randint(3,196); say('press',x,y); G.cmd(f'pressat {x} {y}'); time.sleep(.3*WAIT); G.cmd(f'to {R.randint(3,316)} {R.randint(3,196)}'); time.sleep(.2*WAIT); G.cmd('release')
    else: time.sleep(1*WAIT)
    time.sleep(R.choice((.02,.05,.1,.3,.8))*WAIT)
print('END',n,'actions, seed',seed,flush=True)
