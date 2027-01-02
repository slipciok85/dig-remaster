"""out/*.npz -> takes.dat, see remaster_takes.h. python3 pack.py encode low_side ... : each take as AV1 (4:4:4, colours above, how much is covered below), av1/<name>.<take>.ivf
python3 pack.py join file : all of them"""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2,struct,subprocess,os,time
from calib import soles_of
from scipy import ndimage as nd
KIND={'veW':20,'veR':21,'talk2':15,'idle':0,'talk':1,'walk':2,'run':3,'start':4,'goL':5,'goR':6,'stopL':7,'stopR':8}; SIGHT=['front','slant','side','back','behind']; PEOPLE=['low','brink','maggie','lowsuit','brinksuit','maggiesuit']; BLOCK=12; OUT='/home/claude/work/drawn/out/'; AV='/home/claude/work/drawn/av1/'
def yuv(c):
    c=c.astype(np.float32); r,g,b=c[...,0],c[...,1],c[...,2]; y=.2126*r+.7152*g+.0722*b; return np.round(np.stack([y,(b-y)/1.8556+128,(r-y)/1.5748+128],0)).clip(0,255).astype(np.uint8)
def frame(q):
    "colours go on beyond the edge, or the packing would smear them"
    a=q[...,3]; ok=a>24
    if not ok.any(): c=np.full(q.shape[:2]+(3,),90,np.uint8)
    else:
        small=cv2.erode(ok.astype(np.uint8),np.ones((3,3),np.uint8))>0; use=np.where(small|(a>200),True,False)&ok; use=use if use.any() else ok; d,ix=nd.distance_transform_edt(~use,return_indices=True); c=q[...,:3][ix[0],ix[1]].astype(np.float32); soft=cv2.GaussianBlur(c,(0,0),4); w=np.clip((d-2)/6,0,1)[...,None]; c=c*(1-w)+soft*w; w=np.clip((d-10)/16,0,1)[...,None]; c=c*(1-w)+90*w; c=np.where((a>8)[...,None]&(d<1)[...,None],q[...,:3],c)
    A=np.where(a<10,0,np.where(a>246,255,a)).astype(np.uint8); Y=yuv(c); return np.concatenate([np.concatenate([Y[0],A]),np.concatenate([Y[1],np.full_like(A,128)]),np.concatenate([Y[2],np.full_like(A,128)])])
def takes(name):
    "every take in one file of build.py: (take, D, J, joins, degrees), box"
    z=np.load(OUT+name+'.npz'); b=z['box']; R=[]
    if name.endswith('suit_turn'): import helmetfix; return [('fb',helmetfix.clean(name,z['fb_D']),z['fb_J'],0.,z['fb_deg'])],b # see suitturn.py
    import helmetfix
    if 'suit' in name: return [('idle',helmetfix.clean(name,np.concatenate([z['steer_D'],z['does_D']])),np.concatenate([z['steer_J'],z['does_J']]),0.,None)],b
    for k in z.files:
        if not k.endswith('_D'): continue
        n=k[:-2]; f_=OUT+'runs/%s.npz'%name; q_=np.load(f_) if n=='run' and os.path.exists(f_) else None; R.append((n,z[k] if q_ is None else q_['D'],z[n+'_J'] if q_ is None else q_['J'],float(z[n+'_at']) if n+'_at' in z.files else float(z['joins']) if n=='start' else 0.,z[n+'_deg'] if n+'_deg' in z.files else None))
    D={n:deg for n,_,_,_,deg in R}
    for i,(n,d,j,at,deg) in enumerate(R):
        if n.count('_')==2: f,way,a=n.split('_'); th=D[f]; q=float(th[min(len(th)-1,int(at))]); a=float(a); u=(np.arange(len(d))+1)/(len(d)+1); R[i]=(n,d,j,at,(a+(q-a)*u if way=='in' else q+(a-q)*u).astype(np.float32))
    return R,b
def teeth(D,J,b):
    "they are white, whatever the colours of his clothes have made of them"
    for q,j in zip(D,J):
        x,y=int(j[33,0]*1.10-b[0]),int(j[33,1]*1.15-b[1]); v=q[max(0,y+5):y+42,max(0,x-36):x+36]; 
        if v.size<4000: continue
        c=v[...,:3].astype(np.float32); L=c@np.float32((.3,.55,.15)); w=(np.clip((c[...,2]-c[...,0]-6)/14,0,1)*np.clip((L-90)/40,0,1))[...,None]; v[...,:3]=np.round(c*(1-w)+np.clip(L*1.12+14,0,246)[...,None]*np.float32((1,.985,.965))*w).astype(np.uint8)
def encode(name,crf=26,speed=6,only=None):
    os.makedirs(AV,exist_ok=True); t=time.time(); all_=0; n_=0; R,b=takes(name); M={}
    for n,D,J,at,deg in R:
        if only and n not in only: continue
        if 'suit' not in name and n in ('idle','talk','talk2') and name.split('_')[1] in ('front','slant','side') and not name.startswith('maggie'): D=D.copy(); teeth(D,J,b)
        a=D[...,3].max(0)>8; ys,xs=np.nonzero(a); x0,y0=max(0,xs.min()-2),max(0,ys.min()-2); w=(xs.max()+3-x0+7)//8*8; h=(ys.max()+3-y0+7)//8*8; P=np.zeros((len(D),h,w,4),np.uint8); q=D[:,y0:y0+h,x0:x0+w]; P[:,:q.shape[1],:q.shape[2]]=q; f=AV+'%s.%s'%(name,n)
        raw=b''.join(frame(p).tobytes() for p in P)
        c=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','yuv444p','-s','%dx%d'%(w,2*h),'-r','30','-i','-','-c:v','libaom-av1','-crf',str(crf),'-b:v','0','-usage','realtime','-cpu-used',str(speed),'-g',str(BLOCK),'-keyint_min',str(BLOCK),'-lag-in-frames','0','-row-mt','1','-threads','2','-f','ivf',f+'.ivf']; p=subprocess.run(c,input=raw,capture_output=True); assert p.returncode==0,p.stderr.decode()[-800:]
        s=os.path.getsize(f+'.ivf'); all_+=s; n_+=len(P); near=still(D,J); np.savez(f+'.npz',J=J,at=at,deg=deg if deg is not None else np.zeros(len(P),np.float32),box=np.int32((b[0]+x0,b[1]+y0,w,h)),near=near,off=bottom(D[0],J[0],b) if n=='idle' and 'suit' not in name else np.zeros(2,np.float32))
    print('%s: %d drawings, %.1f MB, %.1f KB each, %d s'%(name,n_,all_/1e6,all_/n_/1e3,time.time()-t),flush=True)
def bottom(d,J,b):
    "how far below the joints of each foot its sole is painted, as he stands"
    r=[]
    for h,t in ((29,31),(30,32)):
        x=(J[h,0]+J[t,0])/2*1.10-b[0]; a=d[:,int(max(0,x-20)):int(x+20),3]>127; ys=np.nonzero(a.any(1))[0]; r.append((ys[-1]+1+b[1])/1.15-max(J[h,1],J[t,1]))
    return np.float32(r)
def soles(J,F,off):
    "J with two more points: each sole as if it lay flat, where it stays while the foot rolls, and where it touches the ground"
    o=[]
    for k,(h,t) in enumerate(((29,31),(30,32))):
        H,T=J[:,h,:2],J[:,t,:2]; y=np.maximum(H[:,1],T[:,1])+off[k]
        if F is None: x=(H[:,0]+T[:,0])/2
        else: w=np.clip((H[:,1]-T[:,1]-F[k][1])/14+.5,0,1); w=w*w*(3-2*w); x=w*(H[:,0]+F[k][0]/2)+(1-w)*(T[:,0]-F[k][0]/2)
        o.append(np.stack([x,y],1))
    return np.concatenate([J[...,:2],np.stack(o,1)],1)
def portrait(i,crf=27,speed=6):
    "a talking portrait: colours only"
    t=time.time(); z=np.load('/home/claude/work/drawn/faces/%02d.npz'%i); D=z['D']; h,w=D.shape[1:3]; raw=[]
    if i==18: D=np.stack([cv2.resize(d[:,8:],(w,h),interpolation=cv2.INTER_CUBIC) for d in D]) # the dark line between two pictures of the sheet
    if i>=16: D=D.copy(); D[:,:3]=D[:,3:4]
    for d in D: Y=yuv(d); raw.append(np.stack([np.concatenate([Y[0],np.full((h,w),255,np.uint8)]),np.concatenate([Y[1],np.full((h,w),128,np.uint8)]),np.concatenate([Y[2],np.full((h,w),128,np.uint8)])]).tobytes())
    f=AV+'face_%02d.portrait'%i; c=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','yuv444p','-s','%dx%d'%(w,2*h),'-r','30','-i','-','-c:v','libaom-av1','-crf',str(crf),'-b:v','0','-usage','realtime','-cpu-used',str(speed),'-g',str(BLOCK),'-keyint_min',str(BLOCK),'-lag-in-frames','0','-row-mt','1','-threads','2','-f','ivf',f+'.ivf']; p=subprocess.run(c,input=b''.join(raw),capture_output=True); assert p.returncode==0,p.stderr.decode()[-500:]
    M=np.stack([cv2.invertAffineTransform(m) for m in z['M']]); np.savez(f+'.npz',near=np.round(np.clip(z['open'],0,1)*255).astype(int),box=np.int32((0,0,w,h)),at=0.,deg=np.zeros(len(D),np.float32),J=np.zeros((len(D),36,2),np.float32),face=M,good=np.ones(len(D),int)); print('portrait %d: %.1f MB  %d s'%(i,os.path.getsize(f+'.ivf')/1e6,time.time()-t),flush=True)
def things(crf=24,speed=6):
    "what he carries, large: t/things.npz"
    z=np.load('/home/claude/work/drawn/t/things.npz'); D,ids=z['D'],z['ids']; n,h,w=D.shape[:3]; f=AV+'things'; c=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','yuv444p','-s','%dx%d'%(w,2*h),'-r','30','-i','-','-c:v','libaom-av1','-crf',str(crf),'-b:v','0','-usage','realtime','-cpu-used',str(speed),'-g','1','-keyint_min','1','-lag-in-frames','0','-row-mt','1','-threads','2','-f','ivf',f+'.ivf']; p=subprocess.run(c,input=b''.join(frame(q).tobytes() for q in D),capture_output=True); assert p.returncode==0,p.stderr.decode()[-500:]
    np.savez(f+'.npz',J=np.zeros((n,36,2),np.float32),box=np.int32((0,0,w,h)),at=0.,deg=ids/16.,near=np.zeros(n,int)); print('%d things, %.1f MB'%(n,os.path.getsize(f+'.ivf')/1e6))
def facing(n,t):
    "of every drawing: from its pixels to those of the face of the standing one"
    f=AV+'%s.%s.face.npz'%(n,t)
    if not os.path.exists(f): return None,None
    z=np.load(f); src=np.load(OUT+n+('_more' if t=='talk2' else '')+'.npz'); J=src[t+'_J'][:,33,:2]; from scipy.ndimage import gaussian_filter1d as gf; M=z['M'].astype(np.float64); cc=z['cc']; good=(cc>(.68 if n.startswith('brink') else .84)); s=np.hypot(M[:,0,0],M[:,1,0]); good&=(s>.88)&(s<1.13)&(np.abs(M[:,1,1]-1)<.13)&(np.abs(M[:,0,1])<.2)&(np.abs(M[:,1,0])<.2)
    A=[]
    for m,(x,y) in zip(M,J): F=np.vstack([m,[0,0,1]]); F=np.array([[1,0,x*1.10-64],[0,1,y*1.15-66],[0,0,1]])@F; A.append(np.linalg.inv(F)[:2])
    A=np.array(A); S=gf(A,1.0,axis=0,mode='wrap' if t=='walk' else 'nearest') if good.all() else A; g2=good.copy(); g2[1:]&=good[:-1]; g2[:-1]&=good[1:]; return S,g2.astype(int)
def set_on(M,cc,at,p):
    "the same for somebody who does something: his head may be bent"
    M=M.astype(np.float64); s=np.hypot(M[:,0,0],M[:,1,0]); t=np.hypot(M[:,0,1],M[:,1,1]); good=(cc>(.72 if p=='brink' else .84))&(s>.85)&(s<1.16)&(t>.85)&(t<1.16)&(np.abs(M[:,0,1])<.5)&(np.abs(M[:,1,0])<.5); A=[]
    for m,(x,y) in zip(M,at): F=np.array([[1,0,x*1.10-64],[0,1,y*1.15-66],[0,0,1]])@np.vstack([m,[0,0,1]]); A.append(np.linalg.inv(F)[:2])
    A=np.array(A); g=good.copy(); g[1:]&=good[:-1]; g[:-1]&=good[1:]; from scipy.ndimage import gaussian_filter1d as gf; S=A.copy(); i=0
    while i<len(A):
        k=i
        while k<len(A) and good[k]==good[i]: k+=1
        if good[i] and k-i>2: S[i:k]=gf(A[i:k],.8,axis=0,mode='nearest')
        i=k
    return S,g.astype(int)
def still(D,J):
    "where he nearly stands there again as in the first drawing"
    s=lambda q:cv2.resize(q.astype(np.float32)*(q[...,3:]/255.),None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA); a=s(D[0]); d=np.array([np.abs(s(q)-a).mean() for q in D]); return (d<max(.6,.10*np.percentile(d,90))).astype(np.uint8)
def packets(f):
    d=open(f,'rb').read(); assert d[:4]==b'DKIF'; o=struct.unpack('<H',d[6:8])[0]; R=[]
    while o<len(d): n=struct.unpack('<I',d[o:o+4])[0]; R.append(d[o+12:o+12+n]); o+=12+n
    return R
def key(n):
    "of a take in the turns -> kind, side"
    if n in ('fb','bf'): return (9 if n=='fb' else 10),0
    a,w,d=n.split('_'); return {('fb','in'):11,('fb','out'):12,('bf','in'):13,('bf','out'):14}[a,w],int(d)//45
def join(out):
    "all that is encoded -> takes.dat"
    import glob,importlib,pickle; M={p:importlib.import_module(p) for p in PEOPLE[:3]}; COST=dict(low=COSTUMES[0],brink=COSTUMES[1],maggie=COSTUMES[2],lowsuit=[],brinksuit=[],maggiesuit=[]); head=b''; T=[]; at_={}; PATCH={**pickle.load(open('/home/claude/work/drawn/patches.pkl','rb')),**pickle.load(open('/home/claude/work/drawn/suitpatches.pkl','rb'))}
    for p in PEOPLE:
        head+=struct.pack('<4i',*(COST[p]+[0]*4)[:4])
        for s in SIGHT:
            if p not in M: head+=struct.pack('<2f',0,0); continue
            c=getattr(M[p],s); o=c.get('origin',(c['middle'],c['sole'])); head+=struct.pack('<2f',c['middle']-o[0],c['sole']-o[1])
        for s in SIGHT[:3]:
            for k in range(6):
                q=PATCH.get((p,s,k)); head+=struct.pack('<2h2H',*(q[0],q[1],q[2].shape[1],q[2].shape[0]) if q else (0,0,0,0)); head+=q[2].astype(np.uint8).tobytes() if q else b''
    for f in sorted(glob.glob(AV+'*.ivf')):
        if os.path.basename(f).startswith(('act.','things','stump.')): continue
        n,t=os.path.basename(f)[:-4].split('.'); z=dict(np.load(f[:-4]+'.npz'))
        if t=='portrait': T.append((int(n[5:]),16,0,z,packets(f),z['face'],z['good'])); continue
        p,s=n.split('_')[:2]; k,sg=(KIND[t],SIGHT.index(s)) if s!='turn' else key(t); ref=AV+'%s_%s.%s.npz'
        if 'suit' in p: z['J']=np.concatenate([z['J'],z['J'][:,29:31]],1); y=np.load(f[:-4]+'.face.npz') if sg<3 and s!='turn' else None; T.append((PEOPLE.index(p),k,sg,z,packets(f),y['F'] if y else None,y['good'] if y else None)); continue
        if s!='turn': W=np.load(ref%(p,s,'walk'))['J']; F=[W[15,31,:2]-W[15,29,:2],W[45,32,:2]-W[45,30,:2]]; off=np.load(ref%(p,s,'idle'))['off']
        else: F=None; off=np.load(ref%(p,'front','idle'))['off']
        z['J']=soles(z['J'],F,off)
        if t in ('walk','run') and s!='turn': z['J'][:,34:36]=soles_of(n)[t]+np.stack([[0,off[0]],[0,off[1]]])[None]
        if p=='low' and s in ('slant','side','turn'): q_=np.stack([z['J'][:,15+k]*.4+z['J'][:,19+k]*.6 for k in (0,1)],1)[...,:2]; z['grip']=(q_[np.arange(len(q_)),q_[...,0].argmin(1)]+(1000-7,3)).astype(np.float32) # the hand ahead of him: the cable hangs from it, see onehand.py
        fc,good=facing('%s_%s'%(p,s),t) if s in SIGHT[:3] and t in ('idle','talk','talk2','walk') else (None,None); at_['%s.%s'%(n,t)]=len(T); T.append((PEOPLE.index(p),k,sg,z,packets(f),fc,good))
    # what they do besides, and which painting of the game means which moment of it
    from acttable import parts,table; from acttakes import SHORT,sight_of; what,clips=parts(); first=len(T)
    for c in clips:
        z=dict(np.load(AV+'act.%s.npz'%c)); who=c.split('_')[0]; suit=who.endswith('suit'); p=next(k for k in SHORT if SHORT[k]==who.replace('suit','')); s=sight_of(c); off=z['off'] if 'off' in z else np.load(ref%(p,s,'idle'))['off']; J=z['J']; z['J']=soles(J,None,off); z['deg']=z['gone'] if 'gone' in z else np.zeros(len(J),np.float32); z['near']=np.minimum(z['quiet'],255).astype(int); fc=good=None
        if len(z['cc']): fc,good=set_on(z['M'],z['cc'],J[:,33,:2],p)
        elif 'F' in z: fc,good=z['F'],z['good']
        import natural; from acttakes import OUT; z['when']=natural.drawings(c,np.load(OUT+c+'.npz')['new'],len(J)); at_['act.'+c]=len(T)
        T.append((PEOPLE.index(p)+(3 if suit else 0),17,SIGHT.index(s),z,packets(AV+'act.%s.ivf'%c),fc,good))
    import bridges; B_=[(q,c) for q,c in bridges.ready() if q['key'][0][0] in clips and q['key'][1][0] in clips]; tail=table(what,first)+struct.pack('<H',len(B_))
    for k,(q,c) in enumerate(B_):
        (u,v,t)=q['key']; z=dict(np.load(AV+'act.%s.npz'%c)); p=q['person']; s=sight_of(c); off=np.load(ref%(p,s,'idle'))['off']; J=z['J']; z['J']=soles(J,None,off); z['deg']=np.zeros(len(J),np.float32); z['near']=np.zeros(len(J),int); fc,good=set_on(z['M'],z['cc'],J[:,33,:2],p) if len(z['cc']) else (None,None); at_['act.'+c]=len(T); T.append((PEOPLE.index(p),17,SIGHT.index(s),z,packets(AV+'act.%s.ivf'%c),fc,good)); tail+=struct.pack('<6H2f',first+clips.index(u[0]),u[1],first+clips.index(v[0]),v[1],first+len(clips)+k,int(t),*q['shift'])
    tail+=score()
    if os.path.exists(AV+'things.ivf'): z=dict(np.load(AV+'things.npz')); T.append((0,18,0,z,packets(AV+'things.ivf'),None,None))
    pickle.dump(at_,open('/home/claude/work/drawn/match/at.pkl','wb')) # which number each film has
    # Brink after he has lost his left hand, see stump.py
    for name,i in sorted(at_.items(),key=lambda q:q[1]):
        for side in (0,1):
            f=AV+'stump.%s.%d'%(name,side)
            if not os.path.exists(f+'.ivf') or not np.load(f+'.npz')['good'].any(): continue
            P=packets(f+'.ivf'); C=np.load(f+'.npz')['C']; n=len(T[i][4]); assert n==len(P)==len(C),(name,n,len(P)); assert os.path.getmtime(f+'.ivf')>os.path.getmtime(AV+name+'.ivf'),name+' has changed since'; J=np.zeros((n,36,2),np.float32); J[:,23]=C; T.append((1,19,side,dict(J=J,box=np.int32((0,0,112,120)),at=float(i),deg=np.zeros(n,np.float32),near=np.load(f+'.npz')['good'].astype(int)),P,None,None))
    tables=sum(18+len(P)*(62+(28 if fc is not None else 0))+(len(P)+1)*4 for p,k,s,z,P,fc,g in T); at=20+len(head)+tables+len(tail); B=[]; D=[]
    for p,k,s,z,P,fc,good in T:
        n=len(P); J=z['J']; assert len(J)==n,(len(J),n,p,k,s); x0,y0,w,h=[int(v) for v in z['box']]; b=struct.pack('<4B3H2hf',p,k,s,int(fc is not None),n,w,h,x0,y0,float(z['at'])); near=z['near']; deg=z['deg']; when=z['when'] if 'when' in z else np.arange(n); b=[b]
        for i in range(n):
            q=[]
            for a,c in ((23,24),(25,26),(27,28),(29,30),(31,32)): q+=[*J[i,a,:2],*J[i,c,:2]]
            q+=[*J[i,33,:2],*J[i,34,:2],*J[i,35,:2]]; q+=[*z['grip'][i]] if 'grip' in z else [0,0]; b.append(struct.pack('<28h',*np.clip(np.round(np.array(q)*16),-32000,32000).astype(int))+struct.pack('<h2H',int(round(float(deg[i])*16)),int(near[i]),int(round(float(when[i])*16))))
        if fc is not None:
            for m,g in zip(fc,good): b.append(struct.pack('<6fI',*np.asarray(m,np.float64).reshape(-1),int(g)))
        o=at
        for q in P: b.append(struct.pack('<I',o)); o+=len(q); D.append(q)
        b.append(struct.pack('<I',o)); at=o; B.append(b''.join(b))
    whole=b'DRTK'+struct.pack('<2I2f',4,len(T),1.10,1.15)+head+b''.join(B)+tail; assert len(whole)==20+len(head)+tables+len(tail),(len(whole),20+len(head)+tables); open(out,'wb').write(whole+b''.join(D)); print('%s: %d takes, %d drawings, %.1f MB'%(out,len(T),sum(len(q[4]) for q in T),os.path.getsize(out)/1e6))
def score(most=160):
    "in which order the game shows the pictures of each scene, and for how long: measured in the game itself, see seq.real(). What is there several times is written once"
    import seq; R=seq.real(); o=[]
    for c in sorted(R):
        L=[]
        for _,_,_,q in R[c]:
            k=tuple((a,min(255,max(1,n))) for a,n in q[:most])
            if len({a for a,_ in k})>1: L.append(k)
        L=sorted(set(L),key=len,reverse=True); keep=[]
        for k in L:
            if not any(len(k)<=len(w) and any(w[i:i+len(k)]==k for i in range(len(w)-len(k)+1)) for w in keep): keep.append(k)
        o+=[struct.pack('<2H',c,len(k))+b''.join(struct.pack('<IB',a,n) for a,n in k) for k in keep]
    print('score: %d scenes, %.0f KB'%(len(o),sum(map(len,o))/1e3)); return struct.pack('<H',len(o))+b''.join(o)
COSTUMES=([14],[15,16,17],[18]); PATCH={}
if __name__=='__main__':
    if sys.argv[1]=='join': join(sys.argv[2])
    if sys.argv[1]=='encode':
        only=sys.argv[-1].split(',') if sys.argv[-1].startswith('idle') else None
        for n in sys.argv[2:-1 if only else None]: encode(n,only=only)
    if sys.argv[1]=='things': things()
    if sys.argv[1]=='faces':
        for i in ([int(q) for q in sys.argv[2:]] or range(19)): portrait(i)
