"""is a drawing whole? what the network draws between two of them can be torn: a hand that is gone for a moment, a leg without a line around it.
python3 clean.py clips [pattern ...]: every drawing of the packed films, the worst of those that were made in between -> match/clean.pkl
python3 clean.py sheet out.jpg first count: them, with their neighbours"""
import sys,os,pickle,glob; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2
K3=np.ones((3,3),np.uint8); K5=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
def marks(q,s=.5):
    "(how much of the outline has its dark line, bare skin, how much is covered, pieces) of a drawing (RGBA, straight)"
    a=q[...,3:]/255.; p=cv2.resize(np.dstack([q[...,:3]*a,q[...,3]]).astype(np.float32),None,fx=s,fy=s,interpolation=cv2.INTER_AREA); A=p[...,3]; on=(A>127).astype(np.uint8); cv2.GaussianBlur(A,(0,0),.7)
    if on.sum()<50: return 1.,0.,0.,0
    c=p[...,:3]/np.maximum(A[...,None]/255.,.02); l=c@np.float32((.3,.59,.11)); l=np.where(on>0,l,999.); low=cv2.erode(l,K5) # the darkest near each spot, inside of him
    e=on-cv2.erode(on,K3); ys,xs=np.nonzero(e); d=low[ys,xs]; r,g,b=c[...,0],c[...,1],c[...,2]; skin=(on>0)&(r>150)&(r-b>50)&(g>80)&(g<200)&(r-g>25)&(r-g<110)&(b>60); n,_,st,_=cv2.connectedComponentsWithStats(on)
    return float((d<92).mean()),float(skin.sum()),float(on.sum()),int((st[1:,4]>40).sum())
if __name__=='__main__' and sys.argv[1]=='test':
    sys.argv=['x','none']+sys.argv[2:]
    import stump
    for n in sys.argv[2:]:
        D,J,b,deg=stump.film(stump.AV+'act.%s.ivf'%n); print(n); M=[marks(q) for q in D]
        for i,m in enumerate(M): print('  %2d line %.3f skin %5.0f covered %6.0f pieces %d'%((i,)+m))
def film(f):
    "a packed film -> drawings one after the other, straight RGBA"
    import subprocess
    z=np.load(f[:-4]+'.npz'); w,h=[int(v) for v in z['box'][2:]]; p=subprocess.Popen(['ffmpeg','-v','error','-threads','1','-i',f,'-f','rawvideo','-pix_fmt','yuv444p','-'],stdout=subprocess.PIPE)
    while True:
        b=p.stdout.read(w*h*6)
        if len(b)<w*h*6: break
        q=np.frombuffer(b,np.uint8).reshape(3,2*h,w); Y,U,V=[q[k,:h].astype(np.float32) for k in range(3)]; a=q[0,h:].copy(); a[a<8]=0; a[a>246]=255; R=Y+1.5748*(V-128); B=Y+1.8556*(U-128); G=(Y-.2126*R-.0722*B)/.7152; yield np.stack([R,G,B,a.astype(np.float32)],-1).round().clip(0,255).astype(np.uint8)
    p.wait()
def judge(M,own):
    "M: the marks of all, own: the numbers of those that were drawn -> how bad each of the others is, 0 fine, 1 hardly to be seen"
    own=sorted(set(own)); S=np.zeros(len(M))
    for a,b in zip(own[:-1],own[1:]):
        for i in range(a+1,b):
            t=(i-a)/(b-a); sk=M[a][1]*(1-t)+M[b][1]*t; cv=M[a][2]*(1-t)+M[b][2]*t; ln=min(M[a][0],M[b][0]); S[i]=max((sk*.96-M[i][1])/max(sk,400)/.06,(ln-.006-M[i][0])/.014,(cv*.985-M[i][2])/max(cv,1)/.02,1.5*(M[i][3]>max(M[a][3],M[b][3])))
    return S
if __name__=='__main__' and sys.argv[1]=='clips':
    AV='/home/claude/work/drawn/av1/'; OUT='/home/claude/work/drawn/t/act/'; R=pickle.load(open('match/clean.pkl','rb')) if os.path.exists('match/clean.pkl') else {}; pat=sys.argv[2:]
    for f in sorted(glob.glob(OUT+'*.npz')):
        c=os.path.basename(f)[:-4]; v=AV+'act.%s.ivf'%c
        if not os.path.exists(v) or (pat and not any(p in c for p in pat)) or 'suit' in c or c.startswith('t') or '27' in c.split('.')[0][-2:]: continue
        if c in R and R[c]['time']==os.path.getmtime(v): continue
        M=[marks(q) for q in film(v)]; new=np.load(f)['new']; own=[int(k) for k in new if k>=0]; S=judge(M,own); R[c]=dict(time=os.path.getmtime(v),M=M,own=own,S=S); print('%-20s %3d drawings, %3d not whole, worst %.1f at %d'%(c,len(M),(S>1).sum(),S.max(),S.argmax()),flush=True); pickle.dump(R,open('match/clean.pkl','wb'))
if __name__=='__main__' and sys.argv[1]=='sheet':
    AV='/home/claude/work/drawn/av1/'; more=len(sys.argv)>5; R=pickle.load(open('match/clean_others.pkl' if more else 'match/clean.pkl','rb')); L=[]; name=lambda c:c+'.ivf' if more else 'act.%s.ivf'%c
    for c,r in R.items():
        S=r['S'].copy()
        while S.max()>1.: k=int(S.argmax()); L.append((float(S[k]),c,k)); S[max(0,k-2):k+3]=0
    L.sort(reverse=True); print(len(L),'places'); L=L[int(sys.argv[3]):int(sys.argv[3])+int(sys.argv[4])]; want={}
    for s,c,k in L: want.setdefault(c,set()).update((k-2,k,k+2))
    G={}
    for c,w in want.items():
        for i,q in enumerate(film(AV+name(c))):
            if i in w: G[c,i]=q
    T=[]
    for s,c,k in L:
        have=[i for (d,i) in G if d==c]; p=[G[c,min(have,key=lambda h:abs(h-i))] for i in (k-2,k,k+2)]; al=np.max([q[...,3] for q in p],0); ys,xs=np.nonzero(al>20); f=lambda q:cv2.resize((q[...,:3]*(q[...,3:]/255.)+np.float32((92,86,96))*(1-q[...,3:]/255.)).astype(np.uint8)[ys.min():ys.max()+1,xs.min():xs.max()+1,::-1],None,fx=.34,fy=.34,interpolation=cv2.INTER_AREA); r=np.hstack([f(q) for q in p]); r=np.pad(r,((13,3),(0,8),(0,0))).copy(); cv2.putText(r,'%s %d %.1f'%(c.split('_',1)[1] if not c.startswith('mag') else c,k,s),(1,10),0,.34,(0,255,255),1); T.append(r)
    rows=[];row=[];w=0
    for t in T+[None]:
        if t is None or w+t.shape[1]>1900:
            H=max(q.shape[0] for q in row); z=np.hstack([np.pad(q,((0,H-q.shape[0]),(0,0),(0,0))) for q in row]); rows.append(np.pad(z,((0,0),(0,1900-z.shape[1]),(0,0)))); row=[];w=0
        if t is not None: row.append(t); w+=t.shape[1]
    cv2.imwrite(sys.argv[2],np.vstack(rows),[1,88]); print(np.vstack(rows).shape)
if __name__=='__main__' and sys.argv[1]=='others':
    "steps, turns, how they stand and talk: each drawing against those before and after it"
    AV='/home/claude/work/drawn/av1/'; f_='match/clean_others.pkl'; R=pickle.load(open(f_,'rb')) if os.path.exists(f_) else {}; pat=sys.argv[2:]
    for f in sorted(glob.glob(AV+'*.ivf')):
        c=os.path.basename(f)[:-4]
        if c.startswith(('act.','stump.','things','face_')) or '.torn' in c or 'suit' in c or (pat and not any(p in c for p in pat)): continue
        if c in R and R[c]['time']==os.path.getmtime(f): continue
        M=np.array([marks(q) for q in film(f)]); n=len(M); S=np.zeros(n)
        for i in range(n):
            I=[j for j in list(range(i-6,i-1))+list(range(i+2,i+7)) if 0<=j<n]
            if len(I)<4: continue
            m=np.median(M[I],0); S[i]=max((m[1]*.95-M[i,1])/max(m[1],400)/.06,(m[0]-.008-M[i,0])/.014,(m[2]*.98-M[i,2])/max(m[2],1)/.02,1.5*(M[i,3]>M[I,3].max()))
        R[c]=dict(time=os.path.getmtime(f),M=M,S=S); print('%-24s %3d drawings, %3d not whole, worst %.1f at %d, line %.3f'%(c,n,(S>1).sum(),S.max(),S.argmax(),M[:,0].min()),flush=True); pickle.dump(R,open(f_,'wb'))
