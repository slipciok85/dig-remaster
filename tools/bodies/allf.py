# every picture of every costume: what was seen in play first (its numbers are used by hand-made lists), then what the animations bring besides. -> f2.pkl
import contextlib,io,os,sys,struct,glob,pickle
os.chdir('/home/claude/work/bodies')
with contextlib.redirect_stdout(io.StringIO()): from troupe import *
SEQ={}
def rd(fn):
    d=open(fn,'rb').read(); o=0
    while o+36<=len(d):
        mg,c,l,t,w,h,n,an,nc=struct.unpack_from('<9i',d,o); o+=36; H_=[struct.unpack_from('<4i',d,o+76*i)+(struct.unpack_from('<15I',d,o+76*i+16),) for i in range(n)]; o+=76*n
        if o+2*w*h>len(d): return
        px=np.frombuffer(d,np.uint8,w*h,o).reshape(h,w); o+=w*h; on=np.frombuffer(d,np.uint8,w*h,o).reshape(h,w)>0; o+=w*h; yield c,l,t,px,on,H_,SEQ.setdefault(c,-1)+1,[],an; SEQ[c]+=1
TONES=np.float32([[225,135,100],[27,27,58],[190,78,8],[8,8,18],[85,50,28],[125,125,135],[245,245,245],[225,185,85],[150,60,10]]); TONE_=np.uint8([1,2,3,4,5,6,7,8,3])
CLASS=TONE_[((lab(np.clip(PL,0,255))[:,None]-lab(TONES)[None])**2).sum(2).argmin(1)]
def crop(f): on=f[4]; yy,xx=np.where(on); u0,u1,v0,v1=xx.min(),xx.max()+1,yy.min(),yy.max()+1; return np.where(on[v0:v1,u0:u1],CLASS[f[3][v0:v1,u0:u1]],0),f[1]-500+u0,f[2]-340+v0
def off(a,b):
    (p,x,y),(q,u,v)=a,b
    if abs(x-u)>3 or abs(y-v)>3 or abs(p.shape[0]-q.shape[0])>4 or abs(p.shape[1]-q.shape[1])>4: return 999
    x0,y0=min(x,u),min(y,v); W=max(x+p.shape[1],u+q.shape[1])-x0; H=max(y+p.shape[0],v+q.shape[0])-y0; A=np.zeros((H,W),np.uint8); B=A.copy(); A[y-y0:y-y0+p.shape[0],x-x0:x-x0+p.shape[1]]=p; B[v-y0:v-y0+q.shape[0],u-x0:u-x0+q.shape[1]]=q; return (A!=B).sum()
if __name__=='__main__':
    F={}; K={}; 
    for f in read('frames_old.bin'): F.setdefault(f[0],[]).append(tuple(f)+(-1,)); K.setdefault(f[0],[]).append(crop(f))
    n0={c:len(v) for c,v in F.items()}; WALK={}
    SQ={'low':([31,32,2,33,34,30],[36,37,38,33,39,35]),'brink':([31,32,33,104,34,30],[106,107,2,104,109,105]),'mag':([31,32,87,2,34,30],[86,82,87,2,88,85])}
    fr=[(40,0),(41,1),(42,1),(42,1),(43,1),(43,1),(40,1),(41,0),(42,0),(42,0),(43,0),(43,0)]
    bk={w:[(45,0),(16,0),(16,0),(16,0),(49,0),(49,0)] for w in('low','brink','mag')}
    for fn in['/tmp/rm_main','/tmp/rm_part1']+sorted(glob.glob('/tmp/rm_c*'))+sorted(glob.glob('/tmp/rm_d*')):
        cnt={}
        for f in rd(fn):
            c,an=f[0],f[8]; q=crop(f)
            if c in(14,15,16,17,18) and an>=4000 and (an%1000 in(0,1,2,3,4,5) or an%1000 in(6,7,8,9,10,11,12)): # in between: 45 away to the right, 135 to us and right, 225 to us and left, 315 away to the left
                j=cnt.get((c,an),0); cnt[c,an]=j+1; who={14:'low',18:'mag'}.get(c,'brink'); d=an//1000-4; g=DG[who]; N=g+20; back=d in(0,3); mi=d in(1,3); n=an%1000; o_=0 if back else 5; m=q[0]; h=m.shape[0]; k=None
                if n==2:
                    st=[g+1,g+1,g+2,N+3,N+4,N+4,N+1,N+2,N+3,N,g+3,g+3] if back else [g+6,g+6,g+7,N+8,N+9,N+9,N+6,N+7,N+8,N+5,g+8,g+8]; k=st[(j-(5 if back else 11))%12]
                elif n in(0,1,3,4,5): k=g+o_
                elif n in(6,7,8,9): k=(g+9 if 3<=j<10 and j%7 in(0,3,4,5,6) else g+5) if not back else (g+4 if 3<=j<10 else g)
                elif n==10: k=g+4+o_ if j>=2 else g+o_
                elif n==11: k,mi=((39,mi) if back and who!='low' else (21 if who!='mag' else 20,d in(0,1))) if h<47 else ((28,mi) if back and who!='low' else (55 if who=='low' else 20 if who=='brink' else 21,d in(0,1))) if h<58 else (g+o_,mi)
                elif n==12: k,mi=((51 if who=='low' else 36,mi) if back else (50 if who=='low' else 35,d==1)) if h>66 else (g+o_,mi)
                F[c].append(f); K[c].append(q); WALK[c,len(F[c])-1]=(who,k,mi); continue
            if c in(14,15,16,17,18) and an%1000==2:
                j=cnt.get((c,an),0); cnt[c,an]=j+1; who={14:'low',18:'mag'}.get(c,'brink'); d=an//1000
                if j<12:
                    sd=(SQ[who][0]+SQ[who][1])[j]; w=(sd,False) if d==3 else (sd,True) if d==1 else (fr[j][0],bool(fr[j][1])) if d==2 else (bk[who][j%6][0],bool(bk[who][j%6][1])!=(j<6))
                    F[c].append(f); K[c].append(q); WALK[c,len(F[c])-1]=(who,)+w; continue
            if c in(14,15,16,17,18) and an%1000 in(11,12) and an//1000<4 and an%1000!=2: # down to the ground, up to something high
                d=an//1000; who={14:'low',18:'mag'}.get(c,'brink'); L=who=='low'; m=q[0]; h=m.shape[0]; w=None
                hr=np.where((m==5)|(m==8)|((m==2)&(who=='mag')))[0]; up=(hr.min() if len(hr) else 0) # what is above the hair
                if an%1000==12 and h>66: w=[(51 if L else 36,False),(50 if L else 35,True),(52 if L else 37,False),(50 if L else 35,False)][d]
                if an%1000==11 and h<47: w=[(54 if L else 39,False),(22 if L else 21,True),(53 if L else 38,False),(22 if L else 21,False)][d]
                if w:
                    F[c].append(f); K[c].append(q); WALK[c,len(F[c])-1]=(who,)+w; continue
            F.setdefault(c,[]); K.setdefault(c,[]); near=any(off(q,k)<(16 if c in(14,15,16,17,18,19) else 24) for k in K[c])
            if not near: F[c].append(f); K[c].append(q)
    for (c,j),w in list(WALK.items()): # the same step seen in play
        for i in range(n0.get(c,0)):
            if off(K[c][i],K[c][j])<14: WALK[c,i]=w
    pickle.dump((F,WALK,n0),open('f2.pkl','wb')); print({c:(n0.get(c,0),len(v)) for c,v in sorted(F.items())},sum(map(len,F.values())),len(WALK))
