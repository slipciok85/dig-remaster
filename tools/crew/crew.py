"""plays every scene without the game and measures how people move: feet that glide, leaps, trembling
python3 crew.py script [scene ...] ; crew.py run ; crew.py measure [scene ...] ; crew.py sheet out.jpg name from to every [cells]"""
import sys,os,struct,zlib,subprocess,pickle; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2
W='/home/claude/work/crew/'; TICK=100.; CELLS=float(os.environ.get('CREWCELLS','2'))
def script(which,name=W+'all.txt',most=70):
    import seq,ridge; from acts import load
    os.chdir('/home/claude/work/drawn'); R=ridge.pictures('match/rm_all'); _,P=load(); at={}
    for n,p in enumerate(P): at.setdefault((p['costume'],p['key']),n)
    REAL=seq.real(); o=[]; kind={(p['costume'],p['key']):p['kind'] for p in P}
    for c in which or sorted(REAL):
        done=set()
        for r,a,d,L in REAL.get(c,[]):
            Q=[]; t=0; all_=sum(min(n,14) for k,n in L if (c,k) in at); far=all_+1 if all_<300 else most # whole, unless it goes on for ever
            for k,n in L:
                if (c,k) not in at or kind[c,k] not in (0,2): continue
                n=min(n,14); Q.append((t,at[c,k])); t+=n
                if t>far: break
            sig=tuple(p for _,p in Q)
            if len(set(sig))<2 or sig in done or any(len(sig)<=len(s) and s[-len(sig):]==sig for s in done): continue
            done.add(sig); o.append('S %d_%d'%(c,a)); o+=['P %.0f %d 200 100 1'%(q*TICK,p) for q,p in Q]+['E %.0f'%(t*TICK)]
    open(name,'w').write('\n'.join(o)+'\n'); print(sum(1 for l in o if l[0]=='S'),'scenes',sum(float(l[2:]) for l in o if l[0]=='E')/1000,'s')
def run(name=W+'all.txt',out=W+'all.bin',cells=CELLS):
    env=dict(os.environ,DISPLAY=':11',CREWTEST=name,CREWOUT=out,CREWCELLS=str(cells),SDL_AUDIODRIVER='dummy',GALLIVM_PERF='nopt'); subprocess.run(['bash','/home/claude/src/x11.sh']); return subprocess.run('../../src/b-linux/scummvm -c /home/claude/work/play/f/now.ini --extrapath=/home/claude/work/testdata --themepath=/home/claude/work/testdata dig > /home/claude/work/crew/log 2>&1',shell=True,cwd='/home/claude/work/crew',env=env).returncode
def scenes(out=W+'all.bin',only=None):
    "-> name, [(ms, [body])]"
    f=open(out,'rb'); name=None; F=[]
    while True:
        h=f.read(4)
        if len(h)<4: break
        if h==b'SCEN':
            l=f.readline().decode()[2:].strip()
            if name is not None and (not only or name in only): yield name,F
            name,F=l,[]; continue
        t,n=struct.unpack('<fi',f.read(8)); B=[]
        for _ in range(n):
            q=f.read(84)
            if len(q)<84: break # it was stopped
            a=struct.unpack_from('<9i',q); b=struct.unpack_from('<11f',q,36); z,=struct.unpack_from('<i',q,80); d=f.read(z)
            B.append(dict(person=a[0],glass=a[1],acts=a[2],take=a[3],kind=a[4],number=a[5],mirrored=a[6],w=a[7],h=a[8],x=b[0],y=b[1],left=b[2],top=b[3],since=b[4],foot=b[5:9],lift=b[9:11],z=d))
        F.append((t,B))
    if name is not None and (not only or name in only): yield name,F
def px(b): return np.frombuffer(zlib.decompress(b['z']),np.uint8).reshape(b['h'],b['w'],4) if b['z'] else np.zeros((1,1,4),np.uint8)
def lay(b,x0,y0,w,h):
    "his picture in a frame of the room, x0 y0 its corner in cells"
    o=np.zeros((h,w,4),np.float32); q=px(b).astype(np.float32); l,t=b['left']-x0,b['top']-y0; M=np.float32([[1,0,l],[0,1,t]]); return cv2.warpAffine(q,M,(w,h),flags=cv2.INTER_LINEAR)
def ground(b):
    "the band around his feet"
    q=px(b); a=q[...,3]>100; ys,xs=np.nonzero(a); return None if len(ys)<30 else (xs.min(),ys.min(),xs.max()+1,ys.max()+1)
def shift(A,B,most):
    "how far B has to be moved to lie on A, and what is left then: whole and half cells"
    best=(1e9,0.,0.); a=A[...,3:]/255.; H,Wd=A.shape[:2]; m=most
    ref=A[m:H-m,m:Wd-m]; n=max(1.,(ref[...,3]>100).sum())
    E={}
    for dy in range(-m,m+1):
        for dx in range(-m,m+1): E[dx,dy]=np.abs(ref-B[m+dy:H-m+dy,m+dx:Wd-m+dx]).sum()/n/4
    (dx,dy),e=min(E.items(),key=lambda q:q[1]); sx=sy=0.
    if abs(dx)<m and E[dx-1,dy]+E[dx+1,dy]>2*e: sx=.5*(E[dx-1,dy]-E[dx+1,dy])/(E[dx-1,dy]+E[dx+1,dy]-2*e)
    if abs(dy)<m and E[dx,dy-1]+E[dx,dy+1]>2*e: sy=.5*(E[dx,dy-1]-E[dx,dy+1])/(E[dx,dy-1]+E[dx,dy+1]-2*e)
    return -(dx+sx),-(dy+sy),e,E[0,0]
def measure(name,F,log=True,step=3):
    "for every body: when his feet glide over the ground, when he leaps, when he trembles"
    out=[]
    n=max(len(B) for _,B in F)
    for k in range(n):
        T=[(t,B[k]) for t,B in F if k<len(B)]; T=[q for q in T if q[1]['z']]
        if len(T)<8: continue
        who='LBM'[T[0][1]['person']] if T[0][1]['person']<3 else str(T[0][1]['person']); gl=[]; le=[]; sh=[]
        for i in range(step,len(T),1):
            (t0,a),(t1,b)=T[i-step],T[i]
            if a['take']==b['take'] and a['number']==b['number'] and a['mirrored']==b['mirrored'] and abs(a['left']-b['left'])<.05 and abs(a['top']-b['top'])<.05: sh.append((t1,0,0,0)); continue
            if i%2 and step>1: continue
            la,lb=ground(a),ground(b)
            if la is None or lb is None: continue
            hb=int(9*CELLS); x0=int(min(a['left']+la[0],b['left']+lb[0]))-8; x1=int(max(a['left']+la[2],b['left']+lb[2]))+8; y1=int(max(a['top']+la[3],b['top']+lb[3]))+8; y0=int(max(a['top']+la[3],b['top']+lb[3]))-hb-8
            A,B_=lay(a,x0,y0,x1-x0,y1-y0),lay(b,x0,y0,x1-x0,y1-y0); dx,dy,e,e0=shift(A,B_,6); sh.append((t1,dx/CELLS,dy/CELLS,e))
            if e<16 and max(abs(dx),abs(dy))/CELLS>.45 and e0>e*1.6: gl.append((t1,round(dx/CELLS,1),round(dy/CELLS,1),round(e)))
        for i in range(1,len(T)):
            (t0,a),(t1,b)=T[i-1],T[i]
            if a['take']==b['take'] and abs(a['number']-b['number'])<3: 
                if np.hypot(a['x']-b['x'],a['y']-b['y'])<3: continue
            la,lb=ground(a),ground(b)
            if la is None or lb is None: continue
            x0=int(min(a['left'],b['left'])); y0=int(min(a['top'],b['top'])); x1=int(max(a['left']+a['w'],b['left']+b['w']))+1; y1=int(max(a['top']+a['h'],b['top']+b['h']))+1; A,B_=lay(a,x0,y0,x1-x0,y1-y0)[...,3]>100,lay(b,x0,y0,x1-x0,y1-y0)[...,3]>100; u=(A&B_).sum()/max(1,(A|B_).sum())
            if u<.72: le.append((round(t1),round(float(u),2),'%d#%d>%d#%d'%(a['take'],a['number'],b['take'],b['number']),b['since']<20))
        # glides that belong together
        G=[]
        for g in gl:
            if G and g[0]-G[-1][-1][0]<80: G[-1].append(g)
            else: G.append([g])
        for g in G: out.append((name,who,'glides',round(g[0][0]),round(g[-1][0]),max(np.hypot(q[1],q[2]) for q in g)*max(1,(g[-1][0]-g[0][0]+50)/50/1.)**.5,g[len(g)//2][1:]))
        for l in le: out.append((name,who,'leaps'+(' soft' if l[3] else ''),l[0],l[0],1-l[1],l[2]))
        # trembling: there and back within a fifth of a second
        S=[q for q in sh if q[3]<14]
        for i in range(2,len(S)-2):
            a,b=S[i-1],S[i]
            if a[1]*b[1]<-.06 or a[2]*b[2]<-.06: out.append((name,who,'trembles',round(b[0]),round(b[0]),max(abs(a[1]),abs(a[2]),abs(b[1]),abs(b[2])),(round(a[1],1),round(a[2],1),round(b[1],1),round(b[2],1))))
    return out
if __name__=='__main__':
    k=sys.argv[1] if len(sys.argv)>1 else ''
    if k=='script': script([int(v) for v in sys.argv[2:]])
    if k=='run': print('ended',run())
    if k=='measure':
        only=set(sys.argv[2:]) or None; ALL=[]
        for name,F in scenes(only=only): ALL+=measure(name,F)
        pickle.dump(ALL,open(W+'found.pkl','wb')); ALL.sort(key=lambda q:-q[5]); print(len(ALL)); print('\n'.join('%s %s %s %d..%d %.2f %s'%q for q in ALL[:80]))
