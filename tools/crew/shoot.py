"""scenes as the game plays them, filmed: python3 shoot.py outdir name frames step command ...   commands as in session.py: L56 load, J:2005 run a script, D:152 use a thing, U:58 1195 0 180 6 255 6 0 1 a costume, K:1355 0 camera, H nobody, W:x,y walk, T:sec wait,
Q:costume wait until somebody wears it (or a comma list), B begin to film (else at the end). SMALL=1, TINY=1 as in film.py"""
import sys,os,time,re,subprocess
sys.path.insert(0,'/home/claude/work/play/f')
from look import *
import film
if __name__=='__main__':
    out,N,step=sys.argv[1]+'/'+sys.argv[2]+'.mp4',int(sys.argv[3]),float(sys.argv[4]); film.OUT=''; g.E['STEPLOG']='1'; (g.E.pop('GALLIVM_PERF',None) if os.environ.get('FASTER') else None); begin(False,style=os.environ.get('STYLE','hd'),movies=False,extra='remaster_language=en subtitles=%s remaster_updates=0 %s'%(os.environ.get('SUBS','false'),os.environ.get('EXTRA',''))); say=lambda *a:print(time.strftime('%H:%M:%S'),*a,flush=True); say('begun'); on=False
    if os.path.exists('/tmp/rm_hold'): os.remove('/tmp/rm_hold')
    def roll():
        global on
        open('/tmp/rm_hold','w').close(); time.sleep(.2) # the network rests while a film is made
        clip(out[:-4],N,int(os.environ.get('WAIT','12')),step); on=True; say('films')
    for q in sys.argv[5:]:
        k,_,r=q.partition(':')
        if k[0]=='L' and k[1:].isdigit():
            n=len(text()); cmd('L '+k[1:]); t0=time.time()
            while os.path.exists('/tmp/rm_play2') and time.time()-t0<500: time.sleep(.3) # shaders that are new take minutes
            time.sleep(4); t0=time.time()
            while time.time()-t0<200:
                m=re.findall(r'WAIT room (\d+): (\d+) ms, (\d+) missing',text()[n:])
                if m and m[-1][2]=='0' and time.time()-t0>5: break
                if not m and time.time()-t0>14: break
                time.sleep(1)
            mouse(1900,1000); mouse(1919,1079); time.sleep(1.5); say(k,'room',st()['room'],'after %d s'%(time.time()-t0))
        elif k=='B': roll()
        elif k=='T': time.sleep(float(r))
        elif k=='Q':
            W=[int(v) for v in r.split(',')]; t0=time.time()
            while time.time()-t0<240:
                s=st(); C=[int(v) for v in re.findall(r'^actor \d+ at -?\d+ -?\d+ costume (\d+)',s['text'],re.M)]
                if any(c in W for c in C): break
                time.sleep(.05)
            say('there is',[c for c in C if c in W],'after %.1f s'%(time.time()-t0))
        elif k=='Y': key(r)
        elif k=='M': cmd(r.replace('|','\n')) # several at the same moment: M:U 0 0 0 0 0 0 4 0 0|U 262 ...
        elif k=='X': open('/tmp/rm_set.new','w').write(r.replace(';','\n')+'\n'); os.rename('/tmp/rm_set.new','/tmp/rm_set'); time.sleep(.6) # what the game knows: C actor class on, B flag value, V variable value
        elif k=='P': s=st(); say('room',s['room'],'camera',s['camx'],s['camy'],[l[:60] for l in s['text'].split('\n') if l.startswith('actor')])
        elif k=='D': cmd('D '+' '.join((r.split(',')+['0','0'])[:3]))
        elif k=='W': cmd('W '+r.replace(',',' '))
        else: cmd(k+' '+r)
        say(q)
    if not on: roll()
    t0=time.time(); fin(); say('done, %.2f s a picture'%((time.time()-t0)/N)); end(); os.remove('/tmp/rm_hold')
