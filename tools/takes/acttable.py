"""what every painting of the game shows, in the drawings: python3 acttable.py fit -> match/still.pkl (where he stands in the paintings that only stand or walk);  parts() -> the table of takes.dat"""
import sys,os,pickle,struct; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2
import actmap,low,brink,maggie
from actfit import fit,lay,paint,FX,FY
from acttakes import MAPS,SHORT,D_,OUT,OPENS,sight_of,scenes
from acts import load,art
from ridge import line,MOVED
P_={'low':(0,low),'brink':(1,brink),'maggie':(2,maggie)}; SIGHT=['front','slant','side','back','behind']; RIM,WIDE=8,40 # the line of what is hidden: every so many pixels of a painting, and so many places further on both sides
EITHER={'front7.0','front7.1','behind6.1','behind6.2'} # it is all the same if these are mirrored
DOES=dict(stands=1,steps=2,acts=3,covered=4)
def beside(p,s): c=getattr(P_[p][1],SIGHT[s]); o=c.get('origin',(c['middle'],c['sole'])); return c['middle']-o[0],c['sole']-o[1]
def still():
    "the ground below him in each of them, and whether he looks the other way"
    A,_=load(); R={}
    for p in P_:
        for kind,L in (('idle',actmap.STAND[p]),('walk',actmap.STEP[p])):
            for s in sorted(set(L.values())):
                z=np.load(D_+'out/%s_%s.npz'%(p,SIGHT[s])); D,b=z[kind+'_D'],z['box']; I=[0] if kind=='idle' else range(0,len(D),2); ways=(False,) if s in (0,4) else (False,True); C=[(m,i,lay(D[i],b,m)) for m in ways for i in I]
                if 604 in L and s==1 and kind=='walk': y=np.load(D_+'out/%s_slant.npz'%p); run=[(m,i,lay(y['run_D'][i],y['box'],m)) for m in (False,True) for i in range(0,len(y['run_D']),2)] if 'run_D' in y.files else []
                for a in sorted(k for k in L if L[k]==s):
                    im=art(A,a); o=paint(im); legs=a in actmap.ABOVE; r=[]
                    for m,i,f in (C+run if a==604 and kind=='walk' else C):
                        x,y,d=fit(o,f,legs); r.append((d,m,i,x,y))
                    r.sort(key=lambda q:q[0]); d,m,i,x,y=r[0]; e=beside(p,s); R[p,a]=(kind,s,m,x+e[0]*(-1 if m else 1),y+e[1],d); other=min([q[0] for q in r if q[1]!=m] or [9]); print(p,a,kind,SIGHT[s],'mirrored' if m else '','at %.0f %.0f'%(x,y),'%.2f, the other way %.2f'%(d,other),flush=True)
    pickle.dump(R,open(D_+'match/still.pkl','wb'))
def rim_of(A,a,place,seen):
    "down to which line it is seen: base, flip, line at every RIM pixels, the first one WIDE of them left of its edge"
    w,h,s,z=A[a]; base,flip=struct.unpack_from('<II',z,0); last=np.frombuffer(z[8:8+2*w],np.int16).astype(np.float32)/16; im=art(A,base)
    if im is None or min(im.shape[:2])<8: return None
    n=w//RIM+2+2*WIDE; at=(np.arange(n)-WIDE)*RIM; co,ax,ay,e,fl=place; dx,dy=MOVED.get(a,(0,0)); ax+=dx; ay+=dy
    v=line(co,a,ax+e*((w-at) if fl else at),seen.get(a,{})) # the same rock in all pictures of the scene
    if v is not None: return base,flip,((v-ay)/e).astype(np.float32)
    im=cv2.resize(im[:,::-1] if flip else im,(w,h),interpolation=cv2.INTER_AREA); al=im[...,3]>127; body=np.where(al.any(0),h-al[::-1].argmax(0),-1); xs=np.arange(w); has=body>0; cut=has&(last<body-14)
    if not cut.any(): return base,flip,np.full(n,4000.,np.float32)
    # columns where it is not cut: the line lies below what is seen there. If it would lie higher up, nothing is in front of him there at all
    v=np.interp(xs,xs[cut],last[cut]); v=np.where(cut,last,np.where(v<body-90,4000.,np.maximum(v,body+2))); v=np.interp(xs,xs[has],v[has]); out=[]
    for x in at:
        l,r=max(0,min(w-1,x-16)),max(1,min(w,x+16)); r=max(r,l+1); q=v[l:r]; out.append(float(np.median(q)))
    return base,flip,np.array(out,np.float32)
def parts():
    "-> what is written, and the clips in the order of their numbers"
    A,P0=load(); S=pickle.load(open(D_+'match/still.pkl','rb')); T=[]; clips=[]; have={}
    def number(c):
        if c not in have: have[c]=len(clips); clips.append(c)
        return have[c]
    for (p,a),(kind,s,m,x,y,d) in S.items():
        w=A[a][0]; T.append(dict(art=a,does=DOES['stands' if kind=='idle' else 'steps'],person=P_[p][0],sight=s,mirrored=int(m),base=-1,w=w,at=(x,y),above=0. if a in actmap.ABOVE else -1.,moments=[],rim=[]))
    for p in P_:
        F=pickle.load(open(D_+'match/fit_%s.pkl'%p,'rb'))
        for a in MAPS[p]:
            L=[]; quick=any(ch in q[2] for q in MAPS[p][a] for ch in 'ah')
            for (c,n,m,x,y,sp,d) in F.get(a,[]):
                f=OUT+c+'.npz'
                if not os.path.exists(f) or not os.path.exists('/home/claude/work/drawn/av1/act.%s.ivf'%c): print('   no clip',c,'for',a); continue
                k=int(np.load(f)['new'][n])
                if k<0: print('   not in the clip',c,n,'for',a); continue
                L.append((number(c),k,2 if c.split('_')[1] in EITHER else int(m),x,y,-sp if m else sp))
            if L: T.append(dict(art=a,does=3,person=P_[p][0],sight=SIGHT.index(sight_of(clips[L[0][0]])),mirrored=L[0][2]&1,base=-1,w=A[a][0],at=(L[0][3],L[0][4]),above=-1.,moments=L,rim=[],quick=quick))
    known={t['art'] for t in T}
    # the suits on their own feet
    if os.path.exists(D_+'match/foot.pkl'):
        for t in pickle.load(open(D_+'match/foot.pkl','rb')): T.append(dict(t,moments=[(number(c),k,m,x,y,sp) for c,k,m,x,y,sp in t['moments']])); known.add(t['art'])
    own={x:q for q in actmap.OWN for x in q[4]}
    n=0; seen=pickle.load(open(D_+'match/seen.pkl','rb')); where={}
    for p in P0:
        for (a,ax,ay,sc,fl,cut) in p['parts']: where.setdefault(a,(p['costume'],ax,ay,sc/p['fine'],bool(fl)))
    for t in T:
        if t['art'] in actmap.PLACE and t['does']==3 and t['art'] in where: # or no picture shows it any more
            dx,dy=actmap.PLACE[t['art']]; _,_,_,e,fl=where[t['art']]; dx=(-dx if fl else dx)/e; dy/=e; t['moments']=[(c,k,m,x+dx,y+dy,sp) for c,k,m,x,y,sp in t['moments']]; t['at']=t['moments'][0][3:5]
    more={t['art'] for t in scenes()}
    for a in range(len(A)) if not isinstance(A,dict) else sorted(A):
        if a in more: continue
        w,h,s,z=A[a]
        if not s&16 or s&32 or a in actmap.KEEP or a not in where: continue # the last: no picture shows it any more
        r=rim_of(A,a,where.get(a,(0,0,0,1,False)),seen)
        if r is not None and a in own: # it has a drawing of its own
            p,sight,m,c,M,stand=own[a]; c='%s_%s'%(SHORT[p],c); k=int(np.load(OUT+c+'.npz')['new'][M[a]]); co,ax,ay,e,fl=where[a]; assert k>=0 and not fl
            q=A[stand]; b_=struct.unpack_from('<II',q[3],0); t=next(t for t in T if t['art']==b_[0]); X,Y=t['at']; X=q[0]-X if b_[1] else X; _,sx,sy,se,_=where[stand]; X,Y=(sx+se*X-ax)/e,(sy+se*Y-ay)/e
            T.append(dict(art=100000+a,does=3,person=P_[p][0],sight=sight,mirrored=m,base=-1,w=w,at=(X,Y),above=-1.,moments=[(number(c),k,m,X,Y,0.)],rim=[],quick=False)); known.add(100000+a); r=(100000+a,0,r[2])
        if r is None or r[0] not in known: continue
        n+=1; T.append(dict(art=a,does=4,person=0,sight=0,mirrored=int(r[1]),base=int(r[0]),w=w,at=tuple(q/where[a][3] for q in MOVED.get(a,(0,0))),above=-1.,moments=[],rim=[float(q) for q in r[2]]))
    for t in scenes(): # those of the scenes, one for each drawing and line
        a=t['art']
        b_=100000+a if t['rim'] is not None else a; L=[]
        if t['clip']: n_=np.load(OUT+t['clip']+'.npz')['new']; assert t['number']<len(n_) or 'SOFT' in os.environ,t; k=int(n_[min(t['number'],len(n_)-1)]); assert k>=0 or 'SOFT' in os.environ,t; k=max(k,0); L=[(number(t['clip']),k,int(t['mirrored']),*t['at'],t.get('spin',0.))]
        T.append(dict(art=b_,does=t['does'],person=P_[t['person']][0]+(3 if t['clip'] and 'suit_' in t['clip'] else 0),sight=SIGHT.index(sight_of(t['clip'])) if t['clip'] else t['sight'],mirrored=int(t['mirrored']),base=-1,w=t['w'],at=tuple(t['at']),above=t.get('above',-1.),moments=L,rim=[],quick=bool(t.get('quick'))))
        if t['rim'] is not None: n+=1; T.append(dict(art=a,does=4,person=0,sight=0,mirrored=0,base=b_,w=t['w'],at=(0,0),above=-2. if t.get('above',-1.)<-1.5 else -1.,moments=[],rim=[float(q) for q in t['rim']])) # -2: the edge is above him
    print(len(T),'paintings,',n,'of them covered,',len(clips),'clips'); return T,clips
def table(T,first):
    b=[struct.pack('<I',len(T))]
    for t in T:
        b.append(struct.pack('<i4Bi4f',t['art'],t['does'],t['person'],t['sight'],t['mirrored'],-2 if t.get('quick') else t['base'],t['w'],t['at'][0],t['at'][1],t['above'])); b.append(struct.pack('<H',len(t['moments'])))
        for c,k,m,x,y,sp in t['moments']: b.append(struct.pack('<3H3f',first+c,k,m,x,y,sp))
        b.append(struct.pack('<H',len(t['rim']))); b.append(np.clip(np.round(np.array(t['rim'],np.float32)*8),-32000,32000).astype('<i2').tobytes())
    return b''.join(b)
if __name__=='__main__':
    if sys.argv[1]=='fit': still()
    if sys.argv[1]=='parts': T,c=parts(); print(len(table(T,0)),'bytes'); print(c)
