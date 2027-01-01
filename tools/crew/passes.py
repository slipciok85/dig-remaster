"""everything in one run of the game, because each new run compiles the shaders anew: python3 passes.py outdir style[:option=value...] job ...
jobs: 126:10[:seconds] a scene on its own board (as onboard.py) -> 126_10.jpg   s44 a saved game: how it stands there and on the way -> s44.jpg
s44/2005 the same, and then a script of the place is played: ten pictures of it -> s44_2005.jpg   r52 a place without a saved game   d44,152 a thing is used there
SMALL=1, TINY=1, FASTER=1 as in the other tools; PLUS=1: New Game+"""
import sys,os,time,re
sys.path.insert(0,'/home/claude/work/play/f'); sys.path.insert(0,'/home/claude/work/anim')
from look import *
import film,cv2,numpy as np,onboard
from onboard import WHERE,SAVE,places
ROOMS=eval(re.search(r'^ROOMS=(\{.*?\})',open('/home/claude/work/anim/tour.py').read(),re.M|re.S).group(1))
def say(*a): print(time.strftime('%H:%M:%S'),*a,flush=True)
def go(c,style):
    "to a place, and wait until everything is there"
    n=len(text()); cmd(c); t0=time.time()
    while os.path.exists('/tmp/rm_play2') and time.time()-t0<600: time.sleep(.2)
    k,v=c.split()[:2]; want=ROOMS.get(int(v)) if k=='L' else int(v) if k=='R' else None; t0=time.time()
    while want and time.time()-t0<420 and st()['room']!=want: time.sleep(.5)
    time.sleep(3); t0=time.time()
    while time.time()-t0<150:
        m=re.findall(r'WAIT room (\d+): (\d+) ms, (\d+) missing',text()[n:])
        if m and m[-1][2]=='0' and time.time()-t0>2.5: break
        if (not m or style!='hd') and time.time()-t0>7: break
        time.sleep(.5)
    mouse(1900,1000); mouse(1919,1079)
def grab():
    shot('/tmp/_pass.png'); return cv2.imread('/tmp/_pass.png')
def label(f,s): f=f.copy(); cv2.putText(f,s,(6,f.shape[0]-8),0,.5,(0,0,0),3); cv2.putText(f,s,(6,f.shape[0]-8),0,.5,(0,255,255),1); return f
def tiles(L,n): L=L+[L[0]*0]*(-len(L)%n); return np.vstack([np.hstack(L[i:i+n]) for i in range(0,len(L),n)])
def board(O,r,c,an,sec,step,style,now):
    if r!=now: go(('L %d'%SAVE[r]) if r in SAVE else 'R %d'%r,style); say('in room',st()['room'])
    P,D=places(c,an); _,ox,oy=WHERE[c]; X=[ox+p[0] for p in P] or [ox+160]; Y=[oy+p[1] for p in P] or [oy+120]; x0,x1,y0,y1=min(X),max(X),min(Y),max(Y); D=min(sec or 6,D if D and D<150 else 6)
    cmd('H'); time.sleep(.3); cmd('K %d %d'%((x0+x1)//2,(y0+y1)//2-20)); time.sleep(1.); cmd('U %d %d %d 180 %d 255'%(c,ox,oy,an)); s=st(); cx,cy=s['camx'],s['camy']; N=max(2,int(D*60/step))
    clip('%d_%d'%(c,an),N,12,step); fin(); cmd('U 0'); time.sleep(.2); v=cv2.VideoCapture(O+'/%d_%d.mp4'%(c,an)); T=[]
    while True:
        ok,f=v.read()
        if not ok: break
        T.append(f)
    if not T: say(c,an,'no pictures'); return
    T=T[::max(1,int(round(.2*60/step)))]; H,W=T[0].shape[:2]; k=H/200.; mid=lambda x:W/2+(x-cx)*k; top=cy-100
    a,b=int(mid(x0-46)),int(mid(x1+46)); u,w=int((y0-86-top)*k),int((y1+16-top)*k); a,b,u,w=max(0,min(a,W-120)),min(W,max(b,120)),max(0,min(u,H-120)),min(H,max(w,120)); L=[label(f[u:w,a:b],'%.1f'%(i*.2)) for i,f in enumerate(T)]
    cv2.imwrite(O+'/%d_%d.jpg'%(c,an),tiles(L,max(1,min(10,1900//max(1,b-a)))),[1,88]); say(c,an,'camera',cx,cy,'people',(round(x0),round(x1),round(y0),round(y1)),len(T))
def saved(O,n,what,script,style):
    go(what,style); time.sleep(1.2); L=[grab()]; s=st(); r=s['room']; x,y=s['x'],s['y']; cmd('W %d %d'%(x+70 if x<230 else x-70,y+8)); time.sleep(1.6); L.append(grab()); cv2.imwrite('%s/%s.jpg'%(O,n),np.vstack([label(f,'%s room %d'%(n,r)) for f in L]),[1,90]); e=st(); say(n,'room',r,(x,y),'->',(e['x'],e['y']))
    if script:
        time.sleep(1.5); cmd(script); clip('%s_%s'%(n,script.split()[1]),80,10,6); fin(); v=cv2.VideoCapture('%s/%s_%s.mp4'%(O,n,script.split()[1])); T=[]
        while True:
            ok,f=v.read()
            if not ok: break
            T.append(f)
        if T: h,w=T[0].shape[:2]; cv2.imwrite('%s/%s_%s.jpg'%(O,n,script.split()[1]),tiles([label(cv2.resize(f,(w//2,h//2),interpolation=cv2.INTER_AREA),'%.1f'%(i*.4)) for i,f in enumerate(T[::4])],4),[1,88])
if __name__=='__main__':
    O=sys.argv[1]; os.makedirs(O,exist_ok=True); film.OUT=O+'/'; style,*more=sys.argv[2].split(':'); g.E['STEPLOG']='1'
    if os.environ.get('FASTER'): g.E.pop('GALLIVM_PERF',None)
    step=float(os.environ.get('STEP','6')); begin(bool(os.environ.get('PLUS')),style=style,movies=False,extra='remaster_language=en subtitles=true remaster_updates=0 '+' '.join(more)); say('begun'); now=None
    for j in sys.argv[3:]:
        try:
            if j[0]=='s': n,_,p=j[1:].partition('/'); saved(O,'s'+n,'L '+n,'J %s 0'%p if p else '',style); now=None
            elif j[0]=='r': saved(O,j,'R '+j[1:],'',style); now=None
            elif j[0]=='d': n,o=j[1:].split(','); saved(O,'d'+n,'L '+n,'D %s 0 0'%o,style); now=None
            else: q=j.split(':'); c,an=int(q[0]),int(q[1]); r=WHERE.get(c,(0,0,0))[0]; board(O,r,c,an,float(q[2]) if len(q)>2 else 0,step,style,now); now=r
        except Exception as e: say(j,'FAILED',repr(e)[:200]); now=None
        if os.path.exists(O+'/stop'): break
    end(); say('passed')
