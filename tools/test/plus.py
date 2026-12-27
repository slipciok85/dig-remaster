"New Game+ from the first picture to every end. plus.py [first] [last]"
import walk
from walk import *
from play import Game
ANSWER={'Asha noru':'To die','The Inventor':None,'The open grave':'Fill the grave','Maggie Robbins':'Tell her the truth','The child':'Yes','One word':'HURRY','Ludger Brink':None,'Cora Miles':'We go home','The power':None,'The last row':'Draw her','The old man':'Sel noru','Ilo\'s mother':"'Ilo",'The one with the closed hand':'Asha noru','The last crystals':None}
BACK={305-300+4:0}
class Plus(Game):
    end=None; own=False; tried={}; ends=[]
    def page(s,q):
        it=[i[0] for i in q['items']]; title=q['body'][0] if q['body'] else ''; text=' '.join(q['body'][1:]); k=0
        if len(it)>1:
            w=ANSWER.get(title)
            if title=='The Inventor': w='Nine' if 'How many' in text else 'Water' if 'opened her eyes' in text else 'open his own hand'
            if title=='The power': w='The heating' if 'The heating' in it else 'The lights'
            if title=='Ludger Brink': w='Sit down' if 'Sit down beside him' in it else 'Answer him'
            if title=='The last crystals': w=s.end or it[0]
            i=[n for n,x in enumerate(it) if w and w in x]; k=i[0] if i else 0
            if not i: s.say('   ??? no answer for',title,it)
        if title.startswith('THE END'): s.ends.append(title)
        s.say('   PAGE',q['heading'],'|',title,'|',text[:90],'|',it,'->',it[k] if k<len(it) else k); return k
    def idle(s,*a,**k):
        q=super().idle(*a,**k)
        if s.own or not q.get('plus') or q['plus'][0]!=1: return q
        s.own=True
        try:
            for t in range(60):
                if q['stage']: q=s.scene(q)
                else:
                    L=[l for l in q['lights'] if s.wants(q,l) and s.tried.get((q['room'],l[0]),0)<3]
                    if not L or q['cut'] or q['verb']==118: break
                    q=s.touch(q,L[0])
        finally: s.own=False
        return q
    sight=False
    def wants(s,q,l):
        i=l[0]
        if 200<=i<210: return i-200==q['plus'][11]
        return True
    def touch(s,q,l):
        i,x,y=l; key=(q['plus'][18]*1000+q['room'],i) if q['stage'] else (q['room'],i); s.tried[key]=s.tried.get(key,0)+1
        for t in range(4):
            m=x-q['cam'][2]
            if 14<m<q['w']-14: break
            s.cmd(f"walk {q['who']} {x} {q['ego'][1]}"); time.sleep(.2); q=Game.idle(s)
        s.say('   light',i,'at',x,y,'in',q['room'],'stage',q['plus'][18]); s.cmd(f'at {x} {y} 1'); time.sleep(.3)
        t0=time.time(); 
        while time.time()-t0<25:
            q=s.snap()
            if q['ctl'] and not q['locked'] and not q['moving'] and not q['msg']: break
            time.sleep(.1)
        time.sleep(.3); return Game.idle(s)
    def scene(s,q):
        "a scene beside the story: everything that shines is touched, the way out last"
        n=q['plus'][18]; t0=time.time()
        while q['stage'] and q['plus'][18]==n and time.time()-t0<240:
            L=q['lights']
            if not L: time.sleep(.2); q=Game.idle(s); continue
            last={1:4,6:4,8:4}.get(n); k=lambda l:(s.tried.get((n*1000+q['room'],l[0]),0)+(.9 if l[0]-300==last else 0)+(.5 if l[0]-300 in {1:(3,),2:(3,),3:(2,),4:(2,),7:(3,),8:(3,),5:(0,4)}.get(n,()) else 0),l[0])
            q=s.touch(q,min(L,key=k))
        s.say('   scene',n,'over after',round(time.time()-t0),'s, back in',q['room']); return q
# what is different this time
ROBOT2=dict(purple=798,blue=799,yellow=800,green=797,red=802,clear=803)
P={}
def pstep(f): P[f.__name__]=f; return f
def other(G):
    G.menu('Look at the other side'); time.sleep(.3); return G.idle()
def world(G):
    if G.snap()['plus'][10]: G.menu('Look back')
    return G.idle()
def purple(G): G.goto(21); G.idle(); G.goto(23); take(G,192)
def bluerod(G): G.goto(68); G.idle()
def grave(G): G.goto(20); G.use(137,163); take(G,159)
def child(G):
    G.goto(23); other(G); world(G)
def lamps(G):
    for r in (19,20,30,68,44):
        G.goto(r); other(G); print('  lamps',G.snap()['plus'][11]); world(G)
def door(G): G.goto(30); G.idle()
def street(G): G.goto(68); other(G); world(G)
def painter(G): G.goto(75); G.idle()
def echoes(G):
    for r in (26,34,92): G.goto(r); other(G); world(G)
OWN=dict(purple=purple,bluerod=bluerod,grave=grave)
EXTRA={'maproom':[child,lamps,door,street,echoes],'labbridge':[painter]}
ORDER=[]
for n,f in walk.W.items():
    ORDER.append((n,OWN.get(n,f)))
    for g in EXTRA.get(n,[]): ORDER.append((g.__name__,g))
def runplus(G,L,save=True):
    for i,(n,f) in L:
        t=time.time(); G.say('STEP+',n,'open:',G.steps()[:6]); walk.ROBOT.update(ROBOT2); f(G); q=G.idle(); S=G.steps(); ok=n not in S or (n=='grave' and G.has(159)); G.say('  ->','done' if ok else 'NOT DONE',round(time.time()-t),'s records',bin(q['plus'][1]).count('1'),'lamps',q['plus'][11],'chapters',bin(q['plus'][14]),'used',q['plus'][4],'next',S[:5])
        if not ok: return n
        if save: G.cmd(f'save {10+i}'); time.sleep(.3)
if __name__=='__main__':
    A=sys.argv[1:]; N=[n for n,f in ORDER]; G=Plus(speed=10); G.log=open(RUN+'plus.log','a')
    if A and A[0]=='new':
        q=G.pages(); i=[k for k,x in enumerate(q['items']) if 'New Game+' in x[0]]; G.cmd(f'pick {i[0]}'); time.sleep(.4); G.cmd('pick 0'); time.sleep(1); G.cmd('speed 10'); begin(G); i=0; A=A[1:] or [N[0]]
    elif A: 
        i=N.index(A[0]); G.cmd('speed 10')
        if G.pages(): q=G.pages(); G.cmd('pick 1'); time.sleep(1.5); G.cmd('speed 10')
        G.cmd(f'load {10+i-1}'); time.sleep(1.5); Game.idle(G)
    G.end=os.environ.get('END'); j=N.index(A[-1])+1 if A else len(N); r=runplus(G,list(enumerate(ORDER))[i:j]); print('STOPPED AT',r) if r else print('ALL')
