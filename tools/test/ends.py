"the other ends of New Game+"
from plus import *
G=Plus(speed=10); G.log=open(RUN+'plus.log','a'); i=[n for n,f in ORDER].index('eye')
def once(end,vars_=()):
    q=G.pages()
    if q: k=[n for n,x in enumerate(q['items']) if x[0]=='Continue']; G.cmd(f'pick {k[0] if k else 0}'); time.sleep(1.5)
    G.cmd('speed 10'); G.cmd(f'load {10+i-1}'); time.sleep(1.5); Game.idle(G); G.end=end; G.ends=[]
    for a,b in vars_: G.cmd(f'var {a} {b}')
    ORDER[i][1](G)
    t=time.time()
    while time.time()-t<60 and not G.ends: G.snap(); time.sleep(.3)
    print('END',end,vars_,'->',G.ends,flush=True)
L={'keep':('Keep one',()),'wheel':("Turn the Inventor",()),'stay':('Stay',()),'plain':(None,((506,0),(513,0))),'counted':(None,((504,6),(506,0),(513,0),(512,8)))}
for a in sys.argv[1:] or L: once(*L[a])
