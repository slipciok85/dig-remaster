"""people under way in the game, one film for each way: python3 walkfilm.py outdir step "save[/room]=name; W x y/frames; W x y/frames; ..." ...
One run of the game. While it is held each command is given and then so many pictures are taken (step 1: sixty in a second, 2: thirty). LIVE=1: the game that runs already
SMALL=1 FASTER=1 as in the other tools"""
import sys,os,time,re,subprocess
sys.path.insert(0,'/home/claude/work/play/f'); sys.path.insert(0,'/home/claude/work/anim')
from look import *
import film
sys.path.insert(0,'/home/claude/work/anim'); from tour import ROOMS
def taken(t=600):
    t0=time.time()
    while os.path.exists('/tmp/rm_play2') and time.time()-t0<t: time.sleep(.03)
say=lambda *a:print(time.strftime('%H:%M:%S'),*a,flush=True)
if __name__=='__main__':
    O=sys.argv[1]; step=float(sys.argv[2]); os.makedirs(O,exist_ok=True); film.OUT=O+'/'; g.E['STEPLOG']='1'
    if os.environ.get('FASTER'): g.E.pop('GALLIVM_PERF',None)
    if not os.environ.get('LIVE'): begin(os.environ.get('PLUS')=='1',style=os.environ.get('STYLE','hd'),movies=False,extra='remaster_language=en subtitles=false remaster_updates=0'+(' remaster_grid=3' if os.environ.get('SMALL') else '')); say('begun')
    for job in sys.argv[3:]:
        first,*ways=[q.strip() for q in job.split(';') if q.strip()]; where,name=first.split('='); save,_,room=where.partition('/')
        if os.path.exists('/tmp/rm_hold'): os.remove('/tmp/rm_hold')
        n=len(text())
        if save: cmd('L '+save)
        else: cmd('R '+room)
        taken(); want=int(room) if room else ROOMS.get(int(save)); t0=time.time()
        while want and time.time()-t0<400 and st()['room']!=want: time.sleep(.5)
        time.sleep(4); t0=time.time()
        while time.time()-t0<200:
            m=re.findall(r'WAIT room (\d+): (\d+) ms, (\d+) missing',text()[n:])
            if m and m[-1][2]=='0' and time.time()-t0>5: break
            if not m and time.time()-t0>12: break
            time.sleep(1)
        mouse(1900,1000); mouse(1919,1079); time.sleep(1); s=st(); say(name,'room',s['room'],'he is at',s['x'],s['y'],[l[6:44] for l in s['text'].split('\n') if l.startswith('actor')])
        # one film of all of it: every command comes at its picture, and nothing is missing in between
        open('/tmp/rm_hold','w').close(); time.sleep(.3); start=0
        if os.path.exists('/tmp/rm_count'): os.remove('/tmp/rm_count')
        clip(name,sum(int(w.rpartition('/')[2]) for w in ways),8,step)
        for w in ways:
            c,_,k=w.rpartition('/')
            # W +80 -5: from where he was in the beginning
            c='|'.join('%s %d %d'%(q[0],s['x']+int(q[1]),s['y']+int(q[2])) if len(q)==3 and q[0] in 'WC' and q[1][0] in '+-' else ' '.join(q) for q in (z.split() for z in c.split('|') if z.strip())) # M 1|W +80 0: he runs
            while start and not os.path.exists('/tmp/rm_capdone'):
                try: n=int(open('/tmp/rm_count').read())
                except Exception: n=0
                if n>=start: break
                time.sleep(.02)
            if c.strip(): cmd(c.strip().replace('|','\n')); taken()
            start+=int(k)
        fin(); s=st(); os.remove('/tmp/rm_hold'); say('filmed',name,'he is at',s['x'],s['y'],'memory',os.popen("ps -o rss= -C scummvm").read().split())
    os.environ.get('LIVE') or end()
