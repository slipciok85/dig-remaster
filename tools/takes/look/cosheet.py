"cosheet.py costume out.jpg [scale]: all pictures of a costume of 1995 in their order, with their numbers"
import sys,os; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/crew','/home/claude/work/pup','/home/claude/work/beasts']
import numpy as np,cv2; os.chdir('/home/claude/work/drawn')
import ridge; from cos import palettes; from acts import load
import seq
c=int(sys.argv[1]); s=int(sys.argv[3]) if len(sys.argv)>3 else 2; R=ridge.pictures('match/rm_all'); _,P=load(); PAL=palettes(20)[-1].astype(np.uint8); real=seq.real(); used=set(k for r,a,d,L in real.get(c,[]) for k,n in L); T=[]; n=0
for i,p in enumerate(P):
    if p['costume']!=c: continue
    q=R.get((c,p['key'])); cell=np.full((110*s,120*s,3),90,np.uint8)
    if q is not None:
        x,y,px,on=q; im=PAL[px][...,:3][...,::-1] if False else PAL[px][...,:3]; h,w=on.shape[:2]
        ox,oy=60+int(x),96+int(y)
        for yy in range(h):
            for xx in range(w):
                if on[yy,xx] and 0<=oy+yy<110 and 0<=ox+xx<120: cell[(oy+yy)*s:(oy+yy+1)*s,(ox+xx)*s:(ox+xx+1)*s]=im[yy,xx]
        cv2.circle(cell,(60*s,96*s),2,(0,255,0),-1)
    cv2.putText(cell,'%d%s %08x'%(n,'' if p['key'] in used else ' NOT',p['key']),(3,13),0,.4,(0,255,255),1); T.append(cell); n+=1
cols=10
while len(T)%cols: T.append(np.zeros_like(T[0]))
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(T[r:r+cols]) for r in range(0,len(T),cols)]),[1,88]); print(n)
