"""the scenes on their own boards: python3 onboard.py outdir style costume:anim[:seconds[:begin]] ...   one run of the game; one sheet for each of them, <outdir>/<costume>_<anim>.jpg
where each of them is played comes from the scripts (/tmp/origins.py) and from the table below. COLS, STEP (seconds between two pictures), WIDE (how many game pixels are seen), FULL=1: the whole screen"""
import sys,os,pickle,subprocess,time,re,math
sys.path.insert(0,'/home/claude/work/play/f')
os.environ.setdefault('SMALL','1')
from look import *
import film,cv2,numpy as np
SAVE={2:11,4:12,5:14,6:15,79:16,10:17,9:19,14:20,15:21,19:22,20:23,23:25,21:28,31:29,34:30,82:35,32:37,62:41,61:43,68:44,63:49,65:50,26:54,58:56,56:58,38:59,48:60,49:62,55:65,88:67,46:69,105:70,73:72,75:74,91:75,78:76,44:77,11:79,3:80,64:82,90:83,22:91,74:93}
WHERE={101:(32,0,0),160:(58,0,0),218:(78,110,183),202:(75,0,0),206:(75,0,0),257:(88,0,300),258:(88,169,424),259:(88,160,400),184:(68,257,0),179:(68,230,124),321:(46,175,126),128:(44,0,0),131:(44,0,0),40:(15,0,0),77:(26,204,55),67:(23,1195,7),44:(23,257,445),100:(32,59,144),99:(32,38,133),103:(32,160,100),104:(32,0,0),105:(32,0,0),107:(32,0,0),114:(32,0,0),108:(32,0,0),109:(32,0,0),110:(32,0,0),111:(32,0,0),112:(32,0,0),113:(32,0,0),117:(33,67,78),151:(55,0,20),173:(64,230,122),174:(64,160,100),189:(73,160,100),199:(73,0,0),215:(78,172,289),223:(52,0,55),213:(78,0,55),214:(78,0,55),229:(82,0,0),230:(82,160,100),54:(20,0,0),94:(29,240,100),306:(105,120,20),307:(105,294,104),308:(105,305,107),309:(105,306,107),310:(105,306,107),312:(105,306,107),
 50:(19,182,124),53:(19,160,100),34:(15,160,440),33:(15,0,0),58:(23,1195,0),60:(23,1195,0),59:(23,1195,0),69:(23,1311,142),70:(23,1414,142),71:(23,477,0),137:(44,31,63),138:(44,261,92),126:(44,0,0),158:(57,160,100),164:(58,0,0),262:(88,0,0),263:(88,0,0),170:(62,0,0),171:(62,0,0),172:(62,0,0),178:(68,469,155),201:(75,122,105),203:(75,0,0),204:(75,320,0),212:(78,0,0),231:(82,135,156),124:(43,0,0)}
def places(c,an):
    "the spots at which somebody stands in it, from the table of the entries"
    sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']; here=os.getcwd(); os.chdir('/home/claude/work/drawn')
    try:
        import seq,edits
        k=seq.played(c); I=[k.index(q) for row,a,dr,S in seq.real()[c] if a==an for q,_ in S if q in k]; P=[q[3:5] for (co,p),F in edits.FIX.items() if co==c for i,q in F.items() if i in I and q and len(q)>4 and not isinstance(q[3],dict)]; D=[sum(n for _,n in S[:-1])+min(S[-1][1],14) for row,a,dr,S in seq.real()[c] if a==an]
        return P,(min(D) if D else 0)/10
    finally: os.chdir(here)
if __name__=='__main__':
    O=sys.argv[1]; os.makedirs(O,exist_ok=True); film.OUT=O+'/'; style=sys.argv[2].split(':'); g.E['STEPLOG']='1'; begin(False,style=style[0],movies=False,extra='remaster_language=en subtitles=true remaster_updates=0 '+' '.join(style[1:])); say=lambda *a:print(time.strftime('%H:%M:%S'),*a,flush=True); say('begun')
    J=[]
    for a in sys.argv[3:]: q=a.split(':'); J.append((WHERE.get(int(q[0]),(0,0,0))[0],int(q[0]),int(q[1]),float(q[2]) if len(q)>2 else 0,float(q[3]) if len(q)>3 else 0))
    J.sort(key=lambda j:j[0]); now=None; STEP=float(os.environ.get('STEP','.3')); COLS=int(os.environ.get('COLS','8')); WIDE=float(os.environ.get('WIDE','0'))
    for r,c,an,sec,first in J:
        if r!=now:
            n=len(text()); cmd(('L %d'%SAVE[r]) if r in SAVE else 'R %d'%r); time.sleep(4); t0=time.time()
            while time.time()-t0<150:
                m=re.findall(r'WAIT room (\d+): (\d+) ms, (\d+) missing',text()[n:])
                if m and m[-1][2]=='0' and time.time()-t0>5: break
                if not m and time.time()-t0>14: break # nothing has to be drawn
                if style[0]!='hd' and time.time()-t0>5: break
                time.sleep(1)
            mouse(1900,1000); mouse(1919,1079); now=r; say('in room',st()['room'],'after %d s'%(time.time()-t0))
        P,D=places(c,an); _,ox,oy=WHERE[c]; X=[ox+p[0] for p in P] or [ox+160]; Y=[oy+p[1] for p in P] or [oy+120]; x0,x1,y0,y1=min(X),max(X),min(Y),max(Y); D=min(sec or 6,D if D and D<150 else 6)
        cmd('H'); time.sleep(.3); cmd('K %d %d'%((x0+x1)//2,(y0+y1)//2-20)); time.sleep(1.2); cmd('U %d %d %d 180 %d 255'%(c,ox,oy,an)); s=st(); cx,cy=s['camx'],s['camy']; N=int(D*15); every=max(1,int(round(STEP*15)))
        if first: time.sleep(first)
        clip('%d_%d'%(c,an),max(2,N),12,4); fin(); cmd('U 0'); time.sleep(.2)
        v=cv2.VideoCapture(O+'/%d_%d.mp4'%(c,an)); T=[]; k=540/200.
        while True:
            ok,f=v.read()
            if not ok: break
            T.append(f)
        T=T[::every]
        if not T: say(c,an,'no pictures'); continue
        H,W=T[0].shape[:2]; k=H/200.; mid=lambda x:W/2+(x-cx)*k; top=cy-100
        if os.environ.get('FULL'): a,b,u,w=0,W,0,H
        else: a,b=int(mid(x0-46)),int(mid(x1+46)); u,w=int((y0-86-top)*k),int((y1+16-top)*k)
        a,b,u,w=max(0,min(a,W-120)),min(W,max(b,120)),max(0,min(u,H-120)),min(H,max(w,120)); L=[]
        for i,f in enumerate(T): q=f[u:w,a:b].copy(); cv2.putText(q,'%.1f'%(i*every/15),(3,12),0,.42,(0,255,255),1); L.append(q)
        n=max(1,min(COLS,1900//max(1,b-a))); L+=[L[0]*0]*(-len(L)%n); cv2.imwrite(O+'/%d_%d.jpg'%(c,an),np.vstack([np.hstack(L[i:i+n]) for i in range(0,len(L),n)]),[1,88]); say(c,an,'camera',cx,cy,'people',(round(x0),round(x1),round(y0),round(y1)),'%d pictures'%len(T))
    end()
