"""every scene in which somebody does something, on its own board: python3 record.py outdir [first [last]]   one run of the game, one film for each -> outdir/<number>_<costume>_<movement>.mp4
the list is jobs(): the order is that of the places. SMALL=1 FASTER=1 as in the other tools; STEP=2: thirty pictures a second; ONLY=58_6,34_8: these only; LIVE=1: the game that runs already"""
import sys,os,time,re,pickle,subprocess
sys.path.insert(0,'/home/claude/work/play/f'); sys.path.insert(0,'/home/claude/work/anim')
from look import *
import film,onboard
from onboard import WHERE,SAVE,places
HERE={**WHERE,1:(5,170,83),8:(5,170,83),20:(88,139,434),37:(15,221,462),44:(1015,257,445),58:(1023,1195,0),67:(1023,1195,7),59:(1023,1195,0),60:(1023,1195,0),45:(1015,260,446),46:(1015,258,445),47:(15,220,442),48:(20,196,99),52:(19,None,None),55:(1015,260,446),57:(20,None,None),68:(23,572,109),72:(23,572,109),73:(23,1362,137),98:(31,None,None),102:(32,0,0),
 127:(44,160,100),153:(57,160,101),154:(57,160,100),155:(57,160,101),188:(73,56,189),232:(82,160,100),260:(88,159,434),261:(88,160,400),305:(105,120,20)}
HERE[262]=HERE[263]=(88,480,300) # that is where the script puts them
HERE[69]=(1023,960,140); HERE[70]=(1023,960,140); HERE[73]=(1023,960,140) # where nobody lies as well
HERE[33]=(15,160,428); HERE[212]=(78,130,189); HERE[213]=HERE[214]=(52,0,55); HERE[215]=(78,172,189); HERE[137]=(44,96,82); HERE[188]=(109,56,189)
# those that crew/all.txt does not have: they come after all the others, so that no number changes
MORE=[(5,1,14,170,83),(5,1,17,170,83),(5,8,6,170,83),(15,38,6,220,442),(15,38,7,220,442),(32,102,7,0,0),(32,106,6,0,0),(44,127,10,160,100),(44,127,4,160,100),(73,190,1,160,100),(15,47,22,220,442),(15,47,23,220,442),(23,71,11,477,0),(44,127,7,160,100),(44,137,17,96,82),(109,188,13,56,189),(109,188,12,56,189)]
PAIR={(59,6):[(60,6)],(59,7):[(60,6)],(59,4):[(60,6)],(60,7):[(59,3)],(60,8):[(59,3)],(60,4):[(59,3)]} # who else is there
OTHER={(47,6):(78,115,186),(47,18):(105,160,150),(48,39):(21,None,None)}
COLOURS={(33,6):1,(53,6):1,(98,6):1,(229,6):1,(102,6):1,(104,6):1,(105,6):2,(106,6):2,(102,7):1,(189,6):3,(199,6):4,(203,6):1,(203,8):1} # some places have others while it goes on, as their scripts set them
LOOKAT={(204,7):(480,100)} # where the camera has to be, when the table does not say where he stands
KEEP={213:78,214:78,188:73,69:23,70:23,73:23} # they were counted among those of this place, and no number is to change
def jobs():
    L=[]; seen=set()
    for l in open('/home/claude/work/crew/numbers.txt'):
        if l[0]!='S': continue
        c,a=map(int,l.split()[1].split('_'))
        if (c,a) in seen: continue
        seen.add((c,a)); r,x,y=OTHER.get((c,a)) or HERE.get(c,(0,None,None)); L.append((r,c,a,x,y))
    # the way through the game
    way=[2,4,5,6,79,10,9,14,15,19,20,1015,1023,23,21,31,33,34,82,32,62,61,68,63,65,26,58,56,57,38,48,49,55,52,88,46,73,75,91,78,44,43,29,11,3,64,90,22,74,105]
    return sorted(L,key=lambda j:(way.index(KEEP.get(j[1],j[0])) if KEEP.get(j[1],j[0]) in way else 99,L.index(j)))+MORE
def say(*a): print(time.strftime('%H:%M:%S'),*a,flush=True)
def rss():
    "how much memory the game has, in MB"
    try: q=os.popen('pgrep -x scummvm').read().split(); return int([l for l in open('/proc/%s/status'%q[-1]) if l.startswith('VmRSS')][0].split()[1])//1024
    except Exception: return 0
def taken(t=900):
    t0=time.time()
    while os.path.exists('/tmp/rm_play2') and time.time()-t0<t: time.sleep(.05)
def to(c,r):
    "right after the start the game may have a saved place of its own to load, and forgets this one"
    for _ in range(6):
        cmd(c); taken(); t0=time.time()
        while time.time()-t0<45:
            if st()['room']==r: return
            time.sleep(.4)
def go(r):
    if os.path.exists('/tmp/rm_hold'): os.remove('/tmp/rm_hold')
    n=len(text())
    if r==1015: r=15; to('L 21',15) # before anybody has dug there
    elif r==1023: r=23; to('L 21',15); time.sleep(3); n=len(text()); to('R 23',23) # before they have found Brink
    elif r==15: # the hole is there only for somebody who comes up through it
        to('L 25',23)
        time.sleep(4); n=len(text()); cmd('D 174 0')
        taken(); t0=time.time()
        while st()['room']!=r and time.time()-t0<420: time.sleep(.4)
    elif r==68: to('L 46',r) # in the other saved game a script of the place holds the camera on its left side
    else: to(('L %d'%SAVE[r]) if r in SAVE else 'R %d'%r,r)
    if r==15: time.sleep(12)
    time.sleep(3); t0=time.time()
    while time.time()-t0<200:
        m=re.findall(r'WAIT room (\d+): (\d+) ms, (\d+) missing',text()[n:])
        if m and m[-1][2]=='0' and time.time()-t0>4: break
        if not m and time.time()-t0>12: break
        time.sleep(1)
    mouse(1900,1000); mouse(1919,1079); s=st(); say('room',s['room'],'he stands at',s['x'],s['y'],'memory',rss(),'MB'); return s
def still():
    "the camera of a wide place glides there; the state is written with each picture, and those can be slow in coming"
    def see(): s=st(); return (s['camx'],s['camy']),os.stat('/tmp/rm_state').st_mtime_ns
    was=see(); n=0; t0=time.time()
    while time.time()-t0<60:
        time.sleep(.15); now=see()
        if now[1]==was[1]: continue
        n=n+1 if now[0]==was[0] else 0; was=now
        if n>4: return
def wide(r):
    "some places keep the camera on one side until a door is open"
    import lights
    if not WIDE: Q=lights.rooms()[0]; WIDE.update({k:v['w'] for k,v in Q.items()}); TALL.update({k:v['h'] for k,v in Q.items()})
    w=WIDE.get(r,0)*(1 if WIDE.get(r,0)>=320 else 8)
    if w>=320: cmd('V 116 160'); taken(); cmd('V 117 %d'%(w-160)); taken()
    h=TALL.get(r,0)
    if h>200: cmd('V 118 100'); taken(); cmd('V 119 %d'%(h-100)); taken()
WIDE={}; TALL={}
TOP=(189,190,199) # the game looks at the upper end of the place then
FACES={(260,6):270} # where he looks there: the scripts of the game say that, and the costume has pictures of its own for it
from parts import region as part_region
def reach(who,x,y):
    "how far the pictures of 1995 reach in this scene (extents.pkl); those that are as large as the place say nothing"
    try: E=pickle.load(open('/home/claude/work/anim/extents.pkl','rb'))
    except Exception: return None
    L=[E[c,a,FACES.get((c,a),180)] for c,a in who if (c,a,FACES.get((c,a),180)) in E]; L=[e for e in L if e[1]-e[0]<250]
    return (x+min(e[0] for e in L),x+max(e[1] for e in L),y+min(e[2] for e in L),y+max(e[3] for e in L)) if L else None
LEAD=.7 # that long it takes until the game has read the command
def begun(f,D,step):
    "away with what was before the first picture of the scene"
    try: n=int(open('/tmp/rm_mark').read())
    except Exception: say('no mark',f); return
    fps=60/step; g=f[:-4]+'.cut.mp4'
    subprocess.run(['ffmpeg','-loglevel','error','-y','-r','%g'%fps,'-i',f,'-vf','trim=start_frame=%d:end_frame=%d,setpts=PTS-STARTPTS'%(max(0,n),max(0,n)+int((D+.4)*fps)),'-r','%g'%fps,'-c:v','libx264','-preset','ultrafast','-crf','12','-g','20','-pix_fmt','yuv420p',g],check=True); os.replace(g,f)
def scene(O,no,r,c,a,x,y,ego,step):
    P,D=places(c,a); x=ego[0] if x is None else x; y=ego[1] if y is None else y; y+=int(os.environ.get('OFFY','0')); X=[x+p[0] for p in P] or [x+(0 if x>20 else 160)]; Y=[y+p[1] for p in P] or [y+(0 if y>20 else 120)]; D=D if D and D<150 else 3.6; D=min(D,16) # what goes on for ever is seen soon enough
    if os.path.exists('/tmp/rm_hold'): os.remove('/tmp/rm_hold')
    [ (cmd('U 0 1 0 0 0 0 %d 0 0'%i),taken()) for i in (3,4,5) ]; time.sleep(.2); wide(r); [(cmd('V %d 100'%v_),taken()) for v_ in (118,119) if c in TOP]; cmd('K %d %d'%LOOKAT.get((c,a),((min(X)+max(X))//2,(min(Y)+max(Y))//2-20))); taken(); cmd('Y %d'%COLOURS.get((c,a),0)); taken(); time.sleep(.8); still(); open('/tmp/rm_hold','w').close()
    who=[(c,a)]+PAIR.get((c,a),[]); ids=[16,21,22] # no script of any of the places uses these
    s=st(); name='%03d_%d_%d'%(no,c,a); time.sleep(.2)
    # the film runs already when the scene begins: so nothing of its beginning is missing. Everybody at the same moment
    if os.environ.get('CROP'): # only what parts.py will show of it is painted, that is four times as quick
        region=part_region
        x_,y_,w_,h_=region(dict(cam=(s['camx'],s['camy']),x=(min(X),max(X)),y=(min(Y),max(Y)),ext=reach(who,x,y)),960,540); m=16
        open('/tmp/rm_crop','w').write('%.5f %.5f %.5f %.5f'%(max(0,x_-m)/960,max(0,y_-m)/540,min(960,w_+2*m)/960,min(540,h_+2*m)/540))
    os.path.exists('/tmp/rm_mark') and os.remove('/tmp/rm_mark'); clip(name,max(20,int((D+.4+LEAD)*60/step)),int(os.environ.get('WAIT','8')),step)
    cmd('\n'.join('U %d %d %d %d %d 255 %d 0 %d'%(c_,x,y,FACES.get((c_,a_),180),a_,i,3 if c_ in (68,137,138,158) else 1) for (c_,a_),i in list(zip(who,ids))[::-1])); taken() # those four are drawn in the dark
    fin(); os.path.exists('/tmp/rm_crop') and os.remove('/tmp/rm_crop'); os.path.exists('/tmp/rm_hold') and os.remove('/tmp/rm_hold'); begun(O+'/'+name+'.mp4',D,step)
    for i in ids[:len(who)]: cmd('U 0 0 0 0 0 0 %d 0 0'%i); taken()
    if (c,a) in COLOURS: cmd('Y 0'); taken()
    pickle.dump(dict(no=no,room=r,c=c,a=a,at=(x,y),cam=(s['camx'],s['camy']),x=(min(X),max(X)),y=(min(Y),max(Y)),ext=reach(who,x,y),D=D),open(O+'/'+name+'.pkl','wb')); say(no,'%d_%d'%(c,a),'%.1f s'%D,'camera',s['camx'],s['camy'],'people',round(min(X)),round(max(X)),round(min(Y)),round(max(Y)))
if __name__=='__main__':
    O=sys.argv[1]; os.makedirs(O,exist_ok=True); film.OUT=O+'/'; g.E['CREWLOG']='1'; J=list(enumerate(jobs(),1)); a,b=(int(sys.argv[2]) if len(sys.argv)>2 else 1),(int(sys.argv[3]) if len(sys.argv)>3 else 999); only=[tuple(map(int,q.split('_'))) for q in os.environ.get('ONLY','').split(',') if q]
    if only: # each place only once
        first={}; J=[j for j in J if (j[1][1],j[1][2]) in only]; [first.setdefault(j[1][0],len(first)) for j in J]; J.sort(key=lambda j:first[j[1][0]])
    if os.environ.get('FASTER'): g.E.pop('GALLIVM_PERF',None)
    if not os.environ.get('LIVE'): begin(False,style=os.environ.get('STYLE','hd'),movies=False,extra='remaster_language=en subtitles=true remaster_updates=0'+(' remaster_grid=3' if os.environ.get('SMALL') else '')); say('begun')
    step=float(os.environ.get('STEP','2')); now=None; ego=(160,120)
    for no,(r,c,an,x,y) in J:
        if not (only and (c,an) in only or not only and a<=no<=b): continue
        if os.path.exists('%s/%03d_%d_%d.pkl'%(O,no,c,an)) and not only: continue
        try:
            if r!=now: s=go(r); ego=(s['x'],s['y']); now=r
            scene(O,no,r,c,an,x,y,ego,step)
        except Exception as e: say(no,c,an,'FAILED',repr(e)[:200]); now=None
        if os.path.exists(O+'/stop'): break
    os.environ.get('LIVE') or end(); say('recorded')
