"""scenes as they come in the game itself, started by what the player does: python3 real.py outdir "save[/room]=name; command; command" ...
after each command it is filmed until nobody does anything any more. STEP=6: ten pictures a second. A command: D thing with, W x y, J script, several at once with |, /80: so many pictures at least, ^300: no more than that"""
import sys,os,time,re,subprocess
sys.path.insert(0,'/home/claude/work/play/f'); sys.path.insert(0,'/home/claude/work/anim')
from look import *
import film
from record import taken
ROOMS=eval(re.search(r'^ROOMS=(\{.*?\})',open('/home/claude/work/anim/tour.py').read(),re.M|re.S).group(1))
def say(*a): print(time.strftime('%H:%M:%S'),*a,flush=True)
def raw(): return st()['text']
def busy(t):
    l=t.split('\n')[0]; g=lambda k:int((re.search(r'\b%s (-?\d+)'%k,l) or [0,0])[1]); return g('moving')!=0 or g('cut')!=0 or g('sent')!=0 or g('msg')!=0 or g('userput')<=0
def main():
    O=sys.argv[1]; step=int(os.environ.get('STEP','6')); os.makedirs(O,exist_ok=True); film.OUT=O+'/'; g.E['STEPLOG']='1'
    if os.environ.get('FASTER'): g.E.pop('GALLIVM_PERF',None)
    if not os.environ.get('LIVE'): begin(os.environ.get('PLUS')=='1',style=os.environ.get('STYLE','hd'),movies=False,extra='remaster_language=en subtitles=true speech_mute=true talkspeed=255 remaster_updates=0')
    for job in sys.argv[2:]:
        first,*ways=[q.strip() for q in job.split(';') if q.strip()]; where,name=first.split('='); save,_,room=where.partition('/')
        if os.path.exists(O+'/'+name+'.mp4'): continue
        try: one(O,step,save,room,name,ways)
        except Exception as e: say('FAILED',name,repr(e))
    os.environ.get('LIVE') or end()
def one(O,step,save,room,name,ways):
    if os.path.exists('/tmp/rm_hold'): os.remove('/tmp/rm_hold')
    n=len(text())
    if save: cmd('L '+save); taken(); want=ROOMS.get(int(save)); t0=time.time()
    while save and want and time.time()-t0<300 and st()['room']!=want: time.sleep(.5)
    if room: time.sleep(4); n=len(text()); cmd('R '+room); taken(); want=int(room); t0=time.time()
    while want and time.time()-t0<200 and st()['room']!=want: time.sleep(.5)
    time.sleep(4); t0=time.time()
    while time.time()-t0<200:
        m=re.findall(r'WAIT room (\d+): (\d+) ms, (\d+) missing',text()[n:])
        if m and m[-1][2]=='0' and time.time()-t0>5: break
        if not m and time.time()-t0>12: break
        time.sleep(1)
    mouse(1900,1000); mouse(1919,1079); time.sleep(1); s=st(); say(name,'room',s['room'],'he is at',s['x'],s['y'])
    open('/tmp/rm_hold','w').close(); time.sleep(.3); part=0; log=[]; L=[]
    def chunk(k=30):
        nonlocal part
        f='%s.p%03d'%(name,part); clip(f,k,8,step); fin(); L.append(O+'/'+f+'.mp4'); part+=1; t=raw(); log.append((part*k,[l[6:44] for l in t.split('\n') if l.startswith('actor')],t.split('\n')[0][:160])); return t
    chunk(10)
    for w in ways:
        c=w; least=0; most=900
        m=re.search(r'/(\d+)',c); least=int(m[1]) if m else 0; c=re.sub(r'/\d+','',c); m=re.search(r'\^(\d+)',c); most=int(m[1]) if m else 900; c=re.sub(r'\^\d+','',c)
        if c.strip(): cmd(c.strip().replace('|','\n')); taken()
        got=0; quiet=0
        while got<most:
            t=chunk(); got+=30; quiet=0 if busy(t) else quiet+1
            if got>=least and quiet>=1 and got>30: break
        say('  ',c.strip(),got,'pictures',raw().split('\n')[0][:120])
    os.remove('/tmp/rm_hold'); l=O+'/'+name+'.txt'; open(l,'w').write(''.join("file '%s'\n"%q for q in L))
    subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',l,'-c','copy',O+'/'+name+'.mp4']); [os.remove(q) for q in L]; os.remove(l); open(O+'/'+name+'.log','w').write('\n'.join(map(str,log))+'\n'); say('filmed',name)
if __name__=='__main__': main()
