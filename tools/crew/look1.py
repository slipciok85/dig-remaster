"""look1.py room[:save] out.jpg "command;command" [seconds between] : a place, then commands of the test build, a picture after each group separated by | """
import sys,os,time,re
A=sys.argv[1:]; sys.argv[1:]=['/tmp/look1d']
sys.path.insert(0,'/home/claude/work/play/f'); sys.path.insert(0,'/home/claude/work/anim')
from look import *
import film,record,cv2,numpy as np
from record import to,taken,SAVE
r=A[0]; out=A[1]; G=A[2].split('|'); wait=float(A[3]) if len(A)>3 else 1.
begin(False,style=os.environ.get('STYLE','hd'),movies=False,extra='remaster_language=en subtitles=true remaster_updates=0 '+os.environ.get('MORE',''))
if ':' in r: r,s=r.split(':'); to('L '+s,int(r))
else: r=int(r); to(('L %d'%SAVE[r]) if r in SAVE else 'R %d'%r,r)
time.sleep(3); n=0; t0=time.time()
while time.time()-t0<200:
    m=re.findall(r'WAIT room (\d+): (\d+) ms, (\d+) missing',text())
    if m and m[-1][2]=='0' and time.time()-t0>6: break
    if not m and time.time()-t0>14: break
    time.sleep(1)
for i,g in enumerate(G):
    for c in [q for q in g.split(';') if q.strip()]: cmd(c.strip()); taken()
    time.sleep(wait); shot('%s_%d.png'%(out[:-4],i))
end()
