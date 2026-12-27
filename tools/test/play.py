"plays the game as somebody would: with clicks. from play import *; G=Game()"
import subprocess,time,os,re,json,sys
RUN='/home/claude/run/'
STEPS=re.findall(r'^\t\{ "(\w+)", \{',open('/home/claude/work/scummvm/engines/scumm/remaster_hints.inc').read(),re.M)
class Stuck(Exception): pass
WAYS={int(k):{int(o):d for o,d in v.items()} for k,v in json.load(open('/tmp/ways.json')).items()}
for a,o,b in ((32,254,30),(33,258,32),(88,580,58),(58,402,88)): WAYS.setdefault(a,{})[o]=[b]
TRAMS={700:854,242:853,494:856,556:857,315:858,553:859,420:860,697:861,382:862,562:863}
CLOSE={100:768,85:568,96:703,97:719,98:735,99:751,40:333,50:0,69:484,59:411,51:372,35:276,76:515,107:804,74:906,90:598,79:536,71:878,14:111,108:812}
FASTN=__import__('os').environ.get('FASTN','')
class Game:
    def __init__(s,out=f'out_fast{FASTN}.txt',cmdf=f'/tmp/digf{FASTN}.cmd',speed=10,log=None):
        s.out=RUN+out; s.cmdf=cmdf; s.speed=speed; s.log=open(log or RUN+'play.log','a'); s.t0=time.time(); s.last=None; s.onroom=None; s.seen=set()
    def say(s,*a):
        t=' '.join(map(str,a)); print(t,flush=True); print(time.strftime('%H:%M:%S'),t,file=s.log,flush=True)
    def cmd(s,*l,wait=20):
        n=os.path.getsize(s.out); open(s.cmdf+'.new','w').write('\n'.join(l)+'\n'); os.replace(s.cmdf+'.new',s.cmdf); t=time.time()
        while os.path.exists(s.cmdf):
            if time.time()-t>wait: raise Stuck('no answer to '+repr(l))
            time.sleep(.004)
        time.sleep(.012); f=open(s.out,errors='replace'); f.seek(n); return f.read()
    def snap(s):
        for _ in range(60):
            t=s.cmd('snap'); m=re.findall(r'^SNAP (.*)$',t,re.M); g=re.findall(r'^PAGE (.*)$',t,re.M)
            if g and not m:
                k=s.page(json.loads(g[-1],strict=False)); s.cmd(f'pick {k}' if k>=0 else 'back'); time.sleep(.15); continue
            if m:
                q=json.loads(m[-1])
                if q['room']!=s.last: s.last=q['room']; s.say('   room',q['room'],'ego',q['ego'][:2])
                if s.onroom and q['ctl'] and (q['room'] not in s.seen): s.seen.add(q['room']); s.onroom(q)
                return q
            time.sleep(.03)
        raise Stuck('no snap')
    def page(s,q):
        "a page of the menu is open: which line to take"
        s.say('   PAGE',q['heading'],'|',' / '.join(q['body'])[:160],'|',[i[0] for i in q['items']]); return 0
    def pages(s):
        g=re.findall(r'^PAGE (.*)$',s.cmd('snap'),re.M); return json.loads(g[-1],strict=False) if g else None
    def menu(s,*L):
        "opens the menu and takes the lines with these words, one after the other"
        s.idle(); s.cmd('key 286'); time.sleep(.3)
        for w in L:
            q=s.pages(); i=[k for k,x in enumerate(q['items']) if w in x[0]] if q else []
            if not i: s.say('NOT IN THE MENU',w,q and [x[0] for x in q['items']]); s.cmd('back'); return False
            s.cmd(f'pick {i[0]}'); time.sleep(.3)
        return True
    def idle(s,secs=90,skip=True,quiet=3,topics=False):
        "waits until the player has control and nothing goes on; cut scenes are skipped"
        t=time.time(); ok=0; n=0
        while time.time()-t<secs:
            q=s.snap(); n+=1
            if q['ctl'] and not q['moving'] and not q['sent'] and not q['msg'] and not q['film']: ok+=1
            else: ok=0
            if ok>=quiet: return q
            if skip and q['film'] and n%4==3: s.cmd('skip')
            if skip and q['msg'] and n%3==2: s.cmd('key 46')
            time.sleep(.06)
        s.say('NOT IDLE',{k:v for k,v in q.items() if k not in('actors','steps')}); return q
    def until(s,f,secs=30,what=''):
        t=time.time()
        while time.time()-t<secs:
            if f(): return True
            q=s.snap()
            if q['film']: s.cmd('skip')
            elif q['msg']: s.cmd('key 46')
            time.sleep(.08)
        s.say('WAITED IN VAIN',what); return False
    def bits(s,*n):
        r={}
        for i in range(0,len(n),6): r.update({int(a):int(b) for a,b in re.findall(r'BIT (\d+) (-?\d+)',s.cmd('b '+' '.join(map(str,n[i:i+6]))))})
        return [r[k] for k in n] if len(n)>1 else r[n[0]]
    def vars(s,*n):
        r={}
        for i in range(0,len(n),6): r.update({int(a):int(b) for a,b in re.findall(r'VAR (\d+) (-?\d+)',s.cmd('v '+' '.join(map(str,n[i:i+6]))))})
        return [r[k] for k in n] if len(n)>1 else r[n[0]]
    def thing(s,o): m=re.search(r'THING \d+ state (\d+) owner (\d+) room (\d+) class (\d+)',s.cmd(f'q {o}')); return dict(zip(('state','owner','room','cls'),map(int,m.groups())))
    def arr(s,a,i,j): return list(map(int,re.search(r'ARRAY \d+(.*)',s.cmd(f'arr {a} {i} {j}')).group(1).split()))
    def xy(s,*n):
        r={}
        for i in range(0,len(n),6): r.update({int(a):(int(b),int(c),int(d)) for a,b,c,d in re.findall(r'XY (\d+) (-?\d+) (-?\d+) (-?\d+)',s.cmd('xy '+' '.join(map(str,n[i:i+6]))))})
        return r
    def steps(s): return [STEPS[i] for i in s.snap()['steps']]
    def has(s,o): return o in s.snap()['inv']
    def hold(s,item):
        "takes a thing out of the bag, as with the mouse"
        for t in range(6):
            q=s.idle()
            if q['held']==item: break
            if q['held']: s.cmd('bagoff' if 0 else 'script 73 0'); continue
            if q['bag']!=1: s.cmd(f"rat {q['w']//2} 12"); time.sleep(.12); q=s.snap()
            slots=s.arr(244,0,39)
            if item not in slots: s.say('NOT IN THE BAG',item,slots); s.close(); return False
            i=slots.index(item); mx=(q['w']-320)//2; s.cmd(f'at {mx+32+i%8*32+16} {30+i//8*25+12}'); time.sleep(.15)
            if item==40: return True
        s.close(); return s.snap()['held']==item
    def close(s):
        for t in range(6):
            q=s.snap()
            if q['bag']!=1: return
            s.cmd(f"rat {q['w']-30} 190"); time.sleep(.12)
    def drop(s): s.close(); s.cmd('script 73 0'); time.sleep(.05)
    def click(s,o,near=None,tries=8,how='click',wait=True,skip=True):
        "a click on a thing; walks nearer when it is not in the picture"
        for t in range(tries):
            q=s.idle(skip=skip) if wait else s.snap()
            m=re.search(r'CLICK at (\d+) (\d+) hits (\d+)',s.cmd(f'{how} {o}'+(f' {near[0]} {near[1]}' if near else '')))
            if m:
                time.sleep(.22); return s.idle(skip=skip) if wait else s.snap()
            R=s.obj(o)
            if R and R[0]==q['room']:
                x=max(8,R[1]); s.cmd(f"walk {q['who']} {x} {max(R[2],q['ego'][1])}"); time.sleep(.15); s.idle(); s.cmd(f"walk {q['who']} {x} {R[2]}"); time.sleep(.1); s.idle()
            else: break
        s.say('CANNOT CLICK',o,s.obj(o),'in',q['room']); return None
    POS={}
    for l in open('/tmp/objs.txt'):
        k=int(l.split()[1])
        for a in re.findall(r"(\d+) (?:'[^']*'|\"[^\"]*\")@(-?\d+),(-?\d+)",l): POS[int(a[0])]=(k,int(a[1]),int(a[2]))
    def obj(s,o): return s.POS.get(o)
    def goto(s,room,tries=14):
        "from place to place through the exits"
        bad={}
        for t in range(tries):
            q=s.idle(); a=q['room']
            if a==room: return q
            if a in CLOSE:
                s.drop() if q['held'] else 0; s.click(CLOSE[a]) if CLOSE[a] else s.cmd('at 100 100'); s.until(lambda:s.snap()['room']!=a,8,f'out of {a}'); continue
            for o in WAYS.get(a,{}):
                if o not in TRAMS and (a,o) not in bad and s.thing(o)['cls']&0x80000000: bad[a,o]=2
            seen={a:None}; L=[a]
            for k in L:
                for o,D in WAYS.get(k,{}).items():
                    for d in D:
                        if d not in seen and bad.get((k,o),0)<2: seen[d]=(k,o); L.append(d)
            if room not in seen: s.say('NO WAY from',a,'to',room); return None
            k=room
            while seen[k][0]!=a: k=seen[k][0]
            o=seen[k][1]; s.drop() if q['held'] else 0
            if o==217 and s.thing(217)['state']!=1: s.airlock()
            if o==216 and s.snap()['ego'][0]<200: s.airlock(out=True)
            if o in TRAMS and 'none' in s.cmd(f'find {o}'): s.click(TRAMS[o]); s.until(lambda:'none' not in s.cmd(f'find {o}'),20,f'tram {o}'); s.idle()
            s.click(o); s.until(lambda:s.snap()['room']!=a,14,f'way {o} from {a}')
            if s.snap()['room']==a: bad[a,o]=bad.get((a,o),0)+1
        s.say('NOT THERE',room,'but',s.snap()['room']); return None
    def airlock(s,out=False):
        "between the nexus and the command center"
        for b in ((219,219) if out else (218,219,219)):
            s.click(b); s.idle()
    def use(s,item,o,near=None):
        if not s.hold(item): return None
        q=s.click(o,near); s.drop(); return q
    def look(s,o): return s.lookbag(o) if o in s.snap()['inv'] else s.use(653,o)
    def lookbag(s,item):
        "looks at a thing in the bag: the magnifying glass, then the thing"
        for t in range(6):
            q=s.idle()
            if q['bag']!=1: s.cmd(f"rat {q['w']//2} 12"); time.sleep(.15); continue
            slots=s.arr(244,0,39); mx=(q['w']-320)//2
            if item not in slots: return None
            for o in (653,item): i=slots.index(o); s.cmd(f'at {mx+32+i%8*32+16} {30+i//8*25+12}'); time.sleep(.25)
            break
        q=s.idle(); return q
    def to(s,x,y): q=s.snap(); s.cmd(f"walk {q['who']} {x} {y}"); time.sleep(.1); return s.idle()
    def topic(s,icon=None,nr=None):
        "asks about something: a click on its picture in the row"
        q=s.idle(topics=True)
        L=q['list'][:max(0,q['topics']-1)]; first=s.vars(247)
        if nr not in L: s.say('NO TOPIC',nr,L); return None
        i=L.index(nr); margin=(q['w']-320)//2
        while i-first>=9: s.cmd(f"at {margin+298} {s.vars(467)+31}"); time.sleep(.2); first=s.vars(247)
        while i<first: s.cmd(f"at {margin+22} {s.vars(467)+31}"); time.sleep(.2); first=s.vars(247)
        s.cmd(f"at {margin+16+(i-first)*32+16} {s.vars(467)+12}"); time.sleep(.3); return s.idle(topics=True)
    def talking(s): return s.snap()['verb']==118
    def askall(s,most=60,skip=(654,655,656)):
        "asks about everything there is to ask"
        done={}
        for t in range(most):
            if not s.talking(): return done
            q=s.idle(); L=[x for x in q['list'][:max(0,q['topics']-1)] if x not in skip]
            new=[x for x in L if done.get(x,0)<1] or [x for x in L if done.get(x,0)<2]
            if not new: return done
            done[new[0]]=done.get(new[0],0)+1; s.topic(nr=new[0])
        return done
    def bye(s):
        for t in range(8):
            if not s.talking(): return
            s.topic(nr=656); time.sleep(.3)
def start(env={}):
    subprocess.run(['./fast.sh'],cwd=RUN,env=dict(os.environ,**env)); time.sleep(4)
