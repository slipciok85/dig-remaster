"""python3 audit.py dump suits.dat scene ...: the best drawings for everybody in these scenes, and how far what they show now is from that -> match/seq/<scene>.pkl, .now.pkl
python3 audit.py list: the scenes, the worst first"""
import sys,os,pickle,struct,zlib,collections; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np
import ridge,seq,actmap,addpose
from acttakes import MAPS,SHORT,D_
from acttable import SIGHT,beside
from acts import load
from seq import CLS,OUT
STILL=pickle.load(open(D_+'match/still.pkl','rb'))
class Now:
    def __init__(s,dump,suits):
        s.R=ridge.pictures(dump); s.A,s.P=load(suits); b=open(suits,'rb').read(); o=4+768+256; n,=struct.unpack_from('<I',b,o); o+=4
        for _ in range(n): w,h,_s,z=struct.unpack_from('<4I',b,o); o+=16+z
        c0,wh,pk=struct.unpack_from('<3I',b,o); m=zlib.decompress(b[o+12:o+12+pk]); d=0; L=[]
        for _ in range(c0):
            co,w,h,x,y,k,parts=struct.unpack_from('<6iI',m,d); d+=28+24*parts+4; L.append(np.frombuffer(m,np.uint8,80,d)); d+=80; r=m[d]; d+=1
            if r: d+=(w*h+7)//8
        s.look=np.array(L); s.by=collections.defaultdict(list); s.key={}; s.memo={}
        for i,p in enumerate(s.P): s.by[p['costume']].append(i); s.key.setdefault((p['costume'],p['key']),i)
        s.box={c:np.array([[s.P[i][q] for q in 'xywh'] for i in L]) for c,L in s.by.items()}; s.own={x:q for q in actmap.OWN for x in q[4]}
    def pose(s,c,k):
        if (c,k) in s.key: return s.key[c,k],True
        if (c,k) in s.memo: return s.memo[c,k],False
        x,y,px,on=s.R[c,k]; h,w=on.shape; look=np.frombuffer(addpose.glance(np.where(on,CLS[px],0).astype(np.uint8)),np.uint8); L=np.array(s.by[c]); q=s.look[L]; ne=q!=look; z=(q==0)|(look==0); f=(q==1)|(look==1); d=np.abs(s.box[c]-np.array([x,y,w,h])).sum(1)+np.where(ne,np.where(z,2,np.where(f,3,1)),0).sum(1); s.memo[c,k]=int(L[int(d.argmin())]); return s.memo[c,k],False
    def __call__(s,c,k,p):
        if c not in s.by: return []
        r=[]
        for (a,ax,ay,sc,fl,cut) in s.P[s.pose(c,k)[0]]['parts']:
            fl=bool(fl); w,h,st,z=s.A[a]
            if a in s.own:
                q=s.own[a]
                if q[0]==p: r.append(('act_%s_%s'%(SHORT[p],q[3]),q[4][a],bool(q[2])))
                continue
            if st&16: a,f=struct.unpack_from('<II',z,0); fl^=bool(f)
            if a in MAPS[p]: r+=[('act_%s_%s'%(SHORT[p],cl),n,('m' in f)!=fl) for cl,n,f in MAPS[p][a]]
            elif (p,a) in STILL: kind,sg,m,*_=STILL[p,a]; r+=[('%s_%s'%(kind,SIGHT[sg]),n,m!=fl) for n in ((0,) if kind=='idle' else (0,12,24,36))]
        return r
    def parts(s,c,k):
        "who is drawn in this picture now, as seq.chosen gives it, and the parts of the painting: person -> (0, clip, number, mirrored, x, y, hidden, 'old', part, line)"
        if not hasattr(s,'fits'): s.fits={p:pickle.load(open(D_+'match/fit_%s.pkl'%p,'rb')) for p in MAPS}
        if c not in s.by: return {},[]
        i,known=s.pose(c,k); P=s.P[i]; R={}; rest=[]
        for q in P['parts']:
            a,ax,ay,sc,fl,cut=q; q=(a,ax,ay,sc*8/P['fine'],fl,int(round(cut*8/P['fine']))); fl=bool(fl); w,h,st,z=s.A[a]; e=sc/P['fine']; line=None; base=a; who=None; own=s.own.get(a)
            if st&16: base,f=struct.unpack_from('<II',z,0); fl^=bool(f); last=np.frombuffer(z[8:8+2*w],np.int16)/16.; line=(lambda u,last=last,ax=ax,ay=ay,e=e,w=w: ay+e*float(last[int(np.clip((u-ax)/e,0,w-1))]))
            for p in MAPS:
                if own and own[0]==p: who=(p,'act_%s_%s'%(SHORT[p],own[3]),own[4][a],bool(own[2]),None)
                elif base in MAPS[p] and base in s.fits[p]: cl,n,m,x,y,sp,d=s.fits[p][base][0]; who=(p,'act_'+cl,n,bool(m),(x,y))
                elif (p,base) in STILL:
                    kind,sg,m,x,y,d=STILL[p,base]; b=beside(p,sg); who=(p,'%s_%s'%(kind,SIGHT[sg]),0 if kind=='idle' else 12,bool(m),(x-(-b[0] if m else b[0]),y-b[1]))
                if who: break
            if not who or not who[4] or who[0] in R: rest.append(q); continue
            p,cl,n,m,(x,y)=who; R[p]=(0.,cl,n,m!=fl,ax+e*(w-x if fl else x),ay+e*y,0.,'old',q,line)
        return R,rest
def main(dump,suits,scenes):
    now=Now(dump,suits); seq.run(dump,scenes,now=now)
    for c in scenes:
        if not os.path.exists(OUT+'%d.pkl'%c): continue
        G=pickle.load(open(OUT+'%d.pkl'%c,'rb')); Z={}
        for k in G:
            for p,(x,y,e,b) in G[k].items():
                a=now(c,k,p); d=[q for q in b if any(q[1]==n and q[3]==m and abs(q[2]-i)<=(2 if n.startswith('act') else 99) for n,i,m in a)]; Z[k,p]=(d[0][0] if d else None,b[0][0],b[0][1:4],a[:2],now.pose(c,k)[1])
        pickle.dump(Z,open(OUT+'%d.now.pkl'%c,'wb'))
def table(far=.08):
    import glob; R=[]; A=seq.real()
    for f in glob.glob(OUT+'*.now.pkl'):
        Z=pickle.load(open(f,'rb')); c=int(os.path.basename(f).split('.')[0]); K=seq.played(c); T=collections.Counter(); steps=0
        for r,a,d,L in A.get(c,[]):
            for k,n in L: T[k]+=n; steps+=n
        L=[]
        for i,k in enumerate(K):
            for p in ('low','brink','maggie'):
                if (k,p) in Z: v=Z[k,p]; L.append((i,k,p,v[0],v[1],(v[0]-v[1]) if v[0] is not None else 9. if not v[3] else .5,T[k]))
        if not L: R.append((0,c,len(K),[],[],0,0)); continue
        bad=[q for q in L if q[5]>far]; none=[q for q in L if q[5]>8]; R.append((sum(q[6]*min(q[5],.6) for q in bad),c,len(K),bad,none,sum(q[6] for q in L),float(np.median([q[5] for q in L]))))
    for w,c,n,bad,none,t,m in sorted(R,key=lambda r:-r[0]): print('%4d: %3d pictures played, %3d far (%4d of %5d steps), %3d without anybody drawn, median %.3f; %s'%(c,n,len(bad),sum(q[6] for q in bad),t,len(none),m,' '.join('%d%s:%.2f'%(q[0],q[2][0],q[5]) for q in bad[:14] if q[5]<8)))
if __name__=='__main__':
    if sys.argv[1]=='list': table()
    else: main(sys.argv[1],sys.argv[2],[int(c) for c in sys.argv[3:]])
