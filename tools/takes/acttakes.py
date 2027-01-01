"""the clips of the actions -> as smooth as they are to be in the game: python3 acttakes.py low brink maggie low_side1.1 ...
-> t/act/<clip>.npz: new number of each old drawing, which ones were needed;  av1/act.<clip>.ivf .npz: the drawings, their joints and faces, and for how long he hardly moves from each on"""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2,os,time,subprocess
import actmap,mid,key,mouths
from views import VIEWS
from pack import frame,BLOCK,AV
D_='/home/claude/work/drawn/'; OUT=D_+'t/act/'; os.makedirs(OUT,exist_ok=True)
SHORT={'low':'low','brink':'brink','maggie':'mag'}; MAPS={'low':actmap.LOW,'brink':actmap.BRINK,'maggie':actmap.MAG}
OPENS=('low_slant52','brink_slant47','low_back39','low_slant28','low_slant30.0','low_slant30.1','low_slant30.4','low_slant31','low_slant32.0','brink_slant9','low_back34','mag_slant7.1','low_back19.0','lowsuit_foot1','low_side9','brink_slant3','low_side10.1','low_side10.2','low_slant16','mag_slant43'); END={'low_side10.1':24,'low_side10.2':18}
SHOVEL=('low_slant35','brink_slant38','low_shovel13','low_shovel15','low_shovel18','brink_shovel4')
ROUND=('low_slant35.3','brink_slant38.3') # the last drawing leads on to the first one
CLOSES=('low_front29.1','low_slant55.0') # he stands there only in the end
NEVER=('brink_slant57.0','brink_slant56.1','brink_slant55.0','brink_slant55.1','lowsuit_slant49','low_side54.0','low_slant54.1','low_slant53.0','mag_slant53.1','low_back45.1','mag_slant45.0','low_slant43.1','low_slant43.2','brink_slant44.0','brink_slant44.1','brink_slant44.2') # neither in the beginning nor in the end
RESTLESS=('mag_slant53.1','low_slant52.1') # as long as nothing else happens it goes on, slowly, to and fro
SHARP={'low_back39.0':(33,34,35,36)} # so fast that he is drawn as a smear: nothing in between
GRIPS=('low_slant12.2',) # he lifts something with both hands: it goes through the middle between them
# those who hold each other: a drawing more for one of them is one more for the other as well, so that they always show the same moment
JOINT={'low_slant21.0':'mag_behind21.0','low_slant21.1':'brink_back21.0','low_slant21.2':'mag_behind21.1'}; JOINT.update({b:a for a,b in list(JOINT.items())})
_ref={}
def ref_of(person,sight):
    if (person,sight) not in _ref: z=np.load(D_+'out/%s_%s.npz'%(person,sight)); _ref[person,sight]=(mouths.face(z['idle_D'][0],z['box'],*z['idle_J'][0,33,:2]),z['idle_J'][0])
    return _ref[person,sight]
def sight_of(clip):
    if clip in VIEWS: return VIEWS[clip]
    s=clip.split('_')[1]; s=s.split('.')[0].rstrip('0123456789'); return 'slant' if s in ('shovel','foot') else s
def used(person):
    "clip -> the drawings that are needed"
    U={}
    for a,L in MAPS[person].items():
        for c,n,f in L: U.setdefault('%s_%s'%(SHORT[person],c),set()).add(n)
    for p,_,_,c,M,_ in actmap.OWN:
        if p==person: U.setdefault('%s_%s'%(SHORT[p],c),set()).update(M.values())
    for t in scenes():
        if t['person']==person and t['clip']: U.setdefault(t['clip'],set()).add(t['number'])
    return U
def scenes():
    "the paintings that poses.py has added: what they show"
    import pickle; f=D_+'match/seq/table.pkl'; return pickle.load(open(f,'rb')) if os.path.exists(f) else []
def small(q): return cv2.resize(q.astype(np.float32)*(q[...,3:]/255.),None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA)
_dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
def moved(a,b):
    "how far the quickest part of him goes from one drawing to the next, in pixels of the drawings"
    g=lambda q:cv2.resize((q[...,:3]*(q[...,3:]/255.)@np.float32((.3,.5,.2))+(255-q[...,3])*.5).astype(np.float32),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA).clip(0,255).astype(np.uint8)
    A,B=g(a),g(b); f=_dis.calc(A,B,None); m=cv2.resize(((a[...,3]>99)|(b[...,3]>99)).astype(np.uint8),(A.shape[1],A.shape[0]),interpolation=cv2.INTER_NEAREST)>0; l=np.hypot(f[...,0],f[...,1])[m]*2; d=np.abs(small(a)-small(b)).mean()*16; return max(float(np.percentile(l,97)),0. if d<1.2 else min(8.,d))
def lasts(clip,a,b):
    "how long it takes from one drawing of the film to another one, where that is slowest"
    import natural,stays; pos,_=natural.steps(clip); stay=stays.stays().get(clip,{}); lo,hi=sorted((a,b)); return max((pos[hi]-pos[lo])/48,sum(stay.get(q,0.) for q in range(lo,hi)))
PAIRNEED={} # clip -> the drawings of it that are needed, for the one beside it
def make(clip,need):
    t0=time.time(); z=np.load(D_+'out/act_%s.npz'%clip); D,J,b=z['D'],z['J'],z['box']; person=next((p for p in SHORT if clip.startswith(SHORT[p]+'_')),None); N=len(D); open_=clip.startswith(OPENS); old=np.arange(N)
    if clip in END: D,J,old=D[:END[clip]],J[:END[clip]],old[:END[clip]]
    n=len(D); inv={int(o):i for i,o in enumerate(old)}; want={inv[k] for k in need if k in inv}
    if want!={inv.get(k) for k in need}: print(clip,'has not all of',sorted(need),n)
    pair=JOINT.get(clip); beside=None
    if pair:
        o_=np.load(D_+'out/act_%s.npz'%pair); f0,f1=z['frames'].tolist(),o_['frames'].tolist(); at=[f1.index(f) if f in f1 else -1 for f in f0]; W_=o_['D']; back={f:i for i,f in enumerate(f0)}; common=[i for i in range(n) if at[i]>=0]; want|={back[f1[k]] for k in PAIRNEED.get(pair,()) if f1[k] in back}|{common[0],common[-1]}; beside=(at,W_); open_=True
    # what nobody ever sees goes: if everything is nearer to one end than to the other, he comes from there and goes back there
    if pair: pass
    elif not open_ and all(k>(n-1)/2 for k in want): D,J,old=D[::-1],J[::-1],old[::-1]; want={n-1-k for k in want}
    if not pair and (open_ or all(k<=(n-1)/2 for k in want)):
        s=[small(q) for q in D]; e=max(want); top=max(np.abs(x-s[0]).mean() for x in s)
        while e+1<n and np.abs(s[e+1]-s[max(want)]).mean()<max(1.1,.10*top): e+=1
        e=min(n-1,max(want)+36,e+1); D,J,old=D[:e+1],J[:e+1],old[:e+1]; open_=True; n=len(D)
    s=[small(q) for q in D]; m=[moved(D[i],D[i+1]) for i in range(n-1)]
    if pair: t_=[small(W_[k]) if k>=0 else None for k in at]; m2=[moved(W_[at[i]],W_[at[i+1]]) if at[i]>=0 and at[i+1]>=0 else 0. for i in range(n-1)]; m=[max(a,b) for a,b in zip(m,m2)]
    # nothing twice: a drawing that is nearly the one before it goes, unless it is needed
    keep=[0]
    for i in range(1,n):
        if i in want or i==n-1 or m[i-1]>1.6 or np.abs(s[i]-s[keep[-1]]).mean()>.35 or (pair and t_[i] is not None and t_[keep[-1]] is not None and np.abs(t_[i]-t_[keep[-1]]).mean()>.35): keep.append(i)
    seq=[]; new={}; far=[]; by=[] # by: whether they are so near to each other that bending them is enough
    for a,i in enumerate(keep):
        new[i]=len(seq); seq.append((i,i,0.))
        if a+1<len(keep):
            j=keep[a+1]; d=m[i] if j==i+1 else max(moved(D[i],D[j]),moved(W_[at[i]],W_[at[j]]) if pair and at[i]>=0 and at[j]>=0 else 0.); far.append((round(d),i)); k=0 if d<6.5 or i in SHARP.get(clip,()) else 1 if d<17 else 2 if d<40 else 3
            if i not in SHARP.get(clip,()): # thirty in a second, at the speed at which this part of the movement is needed
                T=lasts(clip,int(old[i]),int(old[j]))
                if pair and at[i]>=0 and at[j]>=0: T=max(T,lasts(pair,at[i],at[j]))
                k=max(k,min(7,int(np.ceil(T*30-.3))-1,int(d/.45)))
            near_=d<4.
            for q in range(k): seq.append((i,j,(q+1)/(k+1))); by.append(near_)
    job=[(D[i],D[j],float(u)) for i,j,u in seq if u>0]; N_=iter(mid.between([q for q,b_ in zip(job,by) if not b_],2)); G=iter([mid.soft(q[0],q[1],(q[2],))[0] if b_ else next(N_) for q,b_ in zip(job,by)]); E=[];K=[]
    for i,j,u in seq:
        if u==0: E.append(D[i]); K.append(J[i])
        else: E.append(next(G)); K.append(J[i]*(1-u)+J[j]*u)
    for i in range(n):
        if i not in new: new[i]=new[max(k for k in keep if k<=i)]
    # what he holds in his hands goes through this spot
    g=z['grip'] if 'grip' in z.files else ((z['J'][:,15]+z['J'][:,16])*.2+(z['J'][:,19]+z['J'][:,20])*.3)[:,:2] if clip in GRIPS else None
    grip=None if g is None else np.stack([g[old[i]]*(1-u)+g[old[j]]*u if u else g[old[i]] for i,j,u in seq]).astype(np.float32)
    E=np.stack(E); K=np.stack(K).astype(np.float32); number=np.full(N,-1); number[old]=[new[i] for i in range(n)]
    gone=np.float32([z['gone'][old[i]]*(1-u)+z['gone'][old[j]]*u for i,j,u in seq]) if 'gone' in z.files else None
    # in how many of the next ones he hardly moves
    S=[small(q) for q in E]; q=np.zeros(len(E),int); still=max(1.1,.10*max(np.abs(x-S[0]).mean() for x in S))
    for i in range(len(E)):
        k=i
        while k+1<len(E) and k-i<250 and np.abs(S[k+1]-S[i]).mean()<still: k+=1
        q[i]=k-i
    if clip in RESTLESS: q=len(E)-1-np.arange(len(E))
    sg=sight_of(clip); fc=dict(M=np.zeros((0,2,3),np.float32),cc=np.zeros(0))
    if person and sg in ('front','slant','side'): r,rj=ref_of(person,sg); M,cc=mouths.track(E,K,b,r,rj); fc=dict(M=M,cc=cc)
    size=pack(clip,E,K,b,q,open_,fc,grip=grip,gone=gone); np.savez(OUT+clip+'.npz',need=np.array(sorted(need)),new=number,**({'pairneed':np.array(sorted(PAIRNEED.get(pair,())),int)} if pair else {}))
    print('%-14s %3d of %3d drawings%s -> %3d, needed %s, quiet there %s, farthest %s, faces %s: %.2f MB  %d s'%(clip,len(keep),N,' (open)' if open_ else '',len(E),sorted(need),[int(q[number[k]]) for k in sorted(need) if number[k]>=0],sorted(far)[-2:],'%d good'%(fc['cc']>.84).sum() if len(fc['cc']) else '-',size/1e6,time.time()-t0),flush=True)
def pack(clip,D,J,b,quiet,open_,fc,crf=27,speed=6,grip=None,gone=None):
    a=D[...,3].max(0)>8; ys,xs=np.nonzero(a); x0,y0=max(0,xs.min()-2),max(0,ys.min()-2); w=(xs.max()+3-x0+7)//8*8; h=(ys.max()+3-y0+7)//8*8; f=AV+'act.%s'%clip; c=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','yuv444p','-s','%dx%d'%(w,2*h),'-r','30','-i','-','-c:v','libaom-av1','-crf',str(crf),'-b:v','0','-usage','realtime','-cpu-used',str(speed),'-g',str(BLOCK),'-keyint_min',str(BLOCK),'-lag-in-frames','0','-row-mt','1','-threads','2','-f','ivf',f+'.ivf']; p=subprocess.Popen(c,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        for d in D: q=d[y0:y0+h,x0:x0+w]; o=np.zeros((h,w,4),np.uint8); o[:q.shape[0],:q.shape[1]]=q; p.stdin.write(frame(o).tobytes())
        p.stdin.close()
    except BrokenPipeError: pass
    e=p.stderr.read().decode()[-300:]; p.wait()
    if p.returncode: # a fault of libaom with some pictures: a little finer, and it goes through them another way
        assert crf>20,e
        print(clip,'once more, the encoder stopped at',crf,e.strip()[-120:],flush=True); return pack(clip,D,J,b,quiet,open_,fc,crf-1,speed,grip,gone)
    np.savez(f+'.npz',J=J,box=np.int32((b[0]+x0,b[1]+y0,w,h)),quiet=quiet,at=2. if '27.' in clip or clip in NEVER else -1. if clip in JOINT or clip in CLOSES else (0. if open_ else 1.)+(2. if clip.startswith(SHOVEL) else 0.)+(8. if clip in ROUND else 0.),M=fc['M'],cc=fc['cc'],**({'off':np.zeros(2,np.float32)} if 'suit' in clip else {}),**({} if gone is None else {'gone':gone}),**({} if grip is None else {'grip':np.nan_to_num(grip,nan=0.)})); return os.path.getsize(f+'.ivf')
if __name__=='__main__':
    for q in SHORT: PAIRNEED.update({c:v for c,v in used(q).items() if c in JOINT})
    for p in sys.argv[1:]:
        person=next(k for k in SHORT if p==k or p.replace('suit','').startswith(SHORT[k]+'_')); U=used(person)
        for c in ([p] if p in U else sorted(U)):
            src=D_+'out/act_%s.npz'%c; o=OUT+c+'.npz'
            if not os.path.exists(src): print(c,'is not there'); continue
            if os.path.exists(o) and os.path.exists(AV+'act.%s.ivf'%c) and os.path.getmtime(o)>max(os.path.getmtime(src),float(os.environ.get('SINCE','0'))):
                z=np.load(o)
                if all(k<len(z['new']) and z['new'][k]>=0 for k in U[c]) and (c not in JOINT or ('pairneed' in z.files and set(z['pairneed'].tolist())==set(PAIRNEED.get(JOINT[c],())))): continue # all of them are in it
            if 'SINCE' in os.environ: # several at once: who takes this one?
                try: os.close(os.open('/tmp/act.%s.busy'%c,os.O_CREAT|os.O_EXCL))
                except FileExistsError: continue
            if os.path.exists('/tmp/act.stop'): break
            make(c,U[c])
