"""what goes on by itself in several places: python3 tour.py outdir frames step save[,frames[,name]][:command[:command]] ... (T2.5: wait)  one run of the game, one film for each"""
import sys,os,time,re
sys.path.insert(0,'/home/claude/work/play/f')
from look import *
import film
ROOMS={11:2,12:4,14:5,15:6,16:79,17:10,19:9,20:14,21:15,24:15,22:19,23:20,25:23,27:23,32:23,28:21,29:31,30:34,35:82,37:32,41:62,42:62,43:61,44:68,46:68,49:63,50:65,54:26,56:58,58:56,59:38,60:48,62:49,65:55,67:88,69:46,70:105,95:105,72:73,73:73,74:75,75:91,76:78,77:44,79:11,80:3,82:64,83:90,91:22,92:22,93:74}
if __name__=='__main__':
    O=sys.argv[1]; N,step=int(sys.argv[2]),float(sys.argv[3]); film.OUT=O+'/'; g.E['STEPLOG']='1'; (g.E.pop('GALLIVM_PERF',None) if os.environ.get('FASTER') else None); os.environ.get('LIVE') or begin(False,style=os.environ.get('STYLE','hd'),movies=False,extra='remaster_language=en subtitles=false remaster_updates=0 '); say=lambda *a:print(time.strftime('%H:%M:%S'),*a,flush=True); say('begun')
    for q in sys.argv[4:]:
        if os.path.exists('/tmp/rm_hold'): os.remove('/tmp/rm_hold')
        k,*C=q.split(':'); k,*N_=k.split(','); n=len(text()); cmd('L '+k); t0=time.time()
        while os.path.exists('/tmp/rm_play2') and time.time()-t0<600: time.sleep(.2)
        want=ROOMS.get(int(k)); t0=time.time()
        while want and time.time()-t0<600 and st()['room']!=want: time.sleep(.5)
        time.sleep(4); t0=time.time()
        while time.time()-t0<200:
            m=re.findall(r'WAIT room (\d+): (\d+) ms, (\d+) missing',text()[n:])
            if m and m[-1][2]=='0' and time.time()-t0>5: break
            if not m and time.time()-t0>12: break
            time.sleep(1)
        mouse(1900,1000); mouse(1919,1079); time.sleep(1); s=st(); say(k,'room',s['room'],'camera',s['camx'],s['camy'],[l[6:44] for l in s['text'].split('\n') if l.startswith('actor')])
        for c in C: (time.sleep(float(c[1:])) if c[0]=='T' else (cmd(c),time.sleep(.3)))
        open('/tmp/rm_hold','w').close(); time.sleep(.2); clip('t%s%s'%(k,'_'+N_[1] if len(N_)>1 else ''),int(N_[0]) if N_ and N_[0] else N,8,step); fin(); say('filmed',k)
    os.environ.get('LIVE') or end(); os.path.exists('/tmp/rm_hold') and os.remove('/tmp/rm_hold')
