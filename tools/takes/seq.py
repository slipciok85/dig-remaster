"""the scenes where several people do something, picture by picture: who is in it (each of them has colours of his own), and which drawing shows him best
python3 seq.py match dump costume ... -> match/seq/<costume>.pkl: for each picture and person the best drawings: (how far, clip, number, mirrored, x, y of the ground below him, how much of him is hidden)"""
import sys,os,pickle,time,collections; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2
import ridge,match
from oldarts import cells,CELL,N,FX,FY
from acts import load
D='/home/claude/work/drawn/'; OUT=D+'match/seq/'
WHO=[('low',192,208),('brink',208,224),('maggie',224,240)]; W=np.float32([1,1,1,1.4,2.6]) # the last one: how much of it is skin. Arms, hands and the face say what somebody does
_b=open('/home/claude/work/testdata/suits.dat','rb').read(4+768+256); PAL=np.frombuffer(_b[4:4+768],np.uint8).reshape(256,3); CLS=np.frombuffer(_b[772:],np.uint8)
SHOVELS={52,55,57,99,103,104,107,117,137} # scenes with a shovel in somebody's hands
SCALE={} # (costume, person) -> pixels of a painting for one of the game, where the paintings there are now do not say it
def sizes():
    "pixels of a painting for one of the game: costume, person -> the usual one"
    A,P=load(); rows,seen=pickle.load(open(D+'match/old.pkl','rb')); from review import who; R=collections.defaultdict(list); w_={'L':'low','B':'brink','M':'maggie'}
    for p in P:
        for q in p['parts']:
            if q[0] in seen and who(rows[seen[q[0]]]) in w_: R[p['costume'],w_[who(rows[seen[q[0]]])]].append(p['fine']/q[3])
    return {k:float(np.median(v)) for k,v in R.items()}
def parts_of(m,least=1):
    n,l,s,_=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8); return [l==i for i in range(1,n) if s[i,4]>=least]
def is_who(idx,q):
    "Low or Maggie, by the colour of the chest; '' if only legs are seen"
    ys=np.nonzero(q.any(1))[0]; h=ys.max()-ys.min()+1; t=q.copy(); t[ys.min()+int(h*.3):]=False; v=idx[t]; face=(((v>=195)&(v<=197))|(v==211)|(v==212)|((v>=230)&(v<=233))|(v==245)).sum()>=5; t=q.copy(); t[:ys.min()+int(h*.22)]=False; t[ys.min()+int(h*.48):]=False; v=idx[t]; navy=((v>=201)&(v<=203)).mean(); return 'low' if navy>((v>=198)&(v<=200)).mean() else 'maggie' if face else ''
def at_the_dig(idx,on):
    "all three in the colours of Low, but Brink's hair and jacket: Maggie on the left with a hand on Brink, Low on the right"
    crew=(idx>=192)&(idx<240); grey=(idx>=217)&(idx<=221)
    if grey.sum()<40: return {'low':crew}
    xs=np.nonzero(grey.any(0))[0]; grey[:,xs.min()+48:]=False; right=int(np.percentile(np.nonzero(grey)[1],98)); low=np.zeros_like(on); two=np.zeros_like(on)
    for q in parts_of(crew,4):
        x=np.nonzero(q)[1]
        if x.min()>right+14 or x.mean()>right+22: low|=q
        else: two|=q
    ys=np.nonzero(grey.any(1))[0]; edge=np.full(on.shape[0],-1)
    for y in ys: edge[y]=np.nonzero(grey[y])[0].min()
    waist=[edge[y] for y in ys[-8:]]; low_=int(np.median(waist))-1; e=np.where(edge>=0,edge,low_); e[:ys[0]]=edge[ys[0]]-1; e=np.array([int(np.median(e[max(0,i-2):i+3])) for i in range(len(e))]); X=np.arange(on.shape[1])[None]; her=two&(X<e[:,None]); him=two&~her; R={}
    for p,m in (('low',low),('brink',him),('maggie',her)):
        if m.sum()>60: R[p]=m
    return R
def from_above(idx,on):
    "Low and Maggie jump down to where Brink lies: hers are the colours of Low, too"
    crew=(idx>=192)&(idx<240); grey=(idx>=217)&(idx<=221); room=on&~crew; R={}; P=parts_of(crew|room,6); brink=np.zeros_like(on); other=[]
    for q in P:
        if (q&grey).sum()>30: brink|=q
        elif (q&crew).sum()>.5*q.sum(): other.append(q)
    if brink.any(): R['brink']=brink&(crew|room)
    big=[(is_who(idx,q),q) for q in other if q.sum()>=40]; big=[] if sum(q.sum() for _,q in big)<150 else big
    if len(big)>1: n_=[int((q&(idx>=201)&(idx<=203)).sum()) for _,q in big]; j_=int(np.argmax(n_)); big=[('low' if i_==j_ else 'maggie',q) for i_,(_,q) in enumerate(big)] if n_[j_]>90 else big # his shirt
    who=[w for w,_ in big]
    for w,q in big: w=w or ('maggie' if 'low' in who else 'low'); R[w]=R.get(w,False)|q
    for q in other:
        if big and q.sum()<40: w=min(big,key=lambda b:cv2.distanceTransform((~b[1]).astype(np.uint8),cv2.DIST_L2,3)[q].min())[0] or ('maggie' if 'low' in who else 'low'); R[w]=R[w]|q
        elif not big: R['low']=R.get('low',False)|q
    return {p:m for p,m in R.items() if m.sum()>12}
def low_and_her(idx,on):
    "both in the colours of Low, apart from each other"
    crew=(idx>=192)&(idx<240); R={}; big=[(is_who(idx,q),q) for q in parts_of(crew,60)]; who=[w for w,_ in big]
    for w,q in big: w=w or ('maggie' if 'low' in who else 'low'); R[w]=R.get(w,False)|q
    return R
def side_by_side(idx,on):
    "Low on the left and Maggie on the right, in each other's colours, and later they hold hands"
    crew=(idx>=192)&(idx<240); q=np.zeros_like(on)
    for k in parts_of(crew,12): q|=k
    xs=np.nonzero(q.any(0))[0]
    if not len(xs): return {}
    w=xs.max()-xs.min()+1
    ys=np.nonzero(q.any(1))[0]; h=ys.max()-ys.min()+1
    if w<=40 and h<78: t=q.copy(); t[:ys.min()+int(h*.22)]=False; t[ys.min()+int(h*.48):]=False; t=q.copy(); t[ys.min()+int(h*.5):]=False; k=CLS[idx[t]]; return {'low' if ((k==2)|(k==4)).sum()>70 else 'maggie':q}
    n=q.sum(0).astype(float); n=np.convolve(n,np.ones(3)/3,'same'); I=np.arange(xs.min()+int(w*.34),xs.min()+int(w*.68)); cut=int(I[(n[I]+.02*np.abs(I-xs.min()-w*.5)).argmin()]); X=np.arange(on.shape[1])[None]; return {'low':q&(X<cut),'maggie':q&(X>=cut)}
def before_the_gate(idx,on):
    "the thing that they step into has their colours, too"
    crew=(idx>=192)&(idx<240); R={}; P=parts_of(crew,40); X=[(np.nonzero(q)[1].mean(),q) for q in P]
    navy=[(x,q) for x,q in X if (q&(idx>=201)&(idx<=203)).sum()>60 and (q&(idx>=198)&(idx<=200)).sum()>60]
    if navy: x,q=max(navy,key=lambda v:v[0]); R['low']=q
    for x,q in X:
        if navy and q is R['low']: continue
        if (q&(idx==221)).sum()>=5 and (q&(idx>=218)&(idx<=220)).sum()>50: R['brink']=R.get('brink',False)|q
        elif (q&(((idx>=236)&(idx<=238))|((idx>=198)&(idx<=200)))).sum()>.45*q.sum() and q.sum()>150: R['maggie']=R.get('maggie',False)|q
    for p in R: # a black line parts the head from the body, and the hair of two of them is as black
        ys,xs=np.nonzero(R[p]); top=ys.min(); h=xs[ys<top+5]; Y,X=np.indices(on.shape); z=on&(crew|(idx==0)|(idx==225))&~R[p]&(Y>top-22)&(Y<top+9)&(X>h.min()-6)&(X<h.max()+7)
        for q in list(R):
            if q!=p: z&=~R[q]
        n,l=cv2.connectedComponents(cv2.dilate((z|(R[p]&(Y<top+12))).astype(np.uint8),np.ones((5,3),np.uint8)),connectivity=8); u=np.unique(l[R[p]&(Y<top+12)]); z&=np.isin(l,u[u>0]); R[p]=R[p]|z
        z=cv2.morphologyEx(R[p].astype(np.uint8),cv2.MORPH_CLOSE,np.ones((7,1),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0; R[p]=R[p]|(z&on&(Y<top+9)&(Y>top-22)&(X>h.min()-6)&(X<h.max()+7)) # and what lies between them
    return R
def low_alone(idx,on):
    q=(idx>=192)&(idx<240); return {'low':q} if ((idx>=196)&(idx<=203)).sum()>250 else {}
def brink_alone(idx,on): return {'brink':(idx>=192)&(idx<240)}
def by_shirt(idx,on):
    "what he kicks has the colour of his skin: only what touches his shirt or his hair is skin"
    core=((idx>=198)&(idx<=203))|(idx==192)|(idx==193); n,l,s,_=cv2.connectedComponentsWithStats(cv2.dilate(core.astype(np.uint8),np.ones((3,3),np.uint8)),connectivity=8)
    if n<2: return {}
    j_=1+int(s[1:,4].argmax()); w_=l==j_
    for i in range(1,n): # a black line parts the head from the body
        if i!=j_ and s[i,1]+s[i,3]<=s[j_,1]+9 and s[i,0]+s[i,2]>s[j_,0]-3 and s[i,0]<s[j_,0]+s[j_,2]+3: w_|=l==i
    q=core&w_; up=q&(((idx>=201)&(idx<=203))|(idx<=193)); s_=((idx>=194)&(idx<=197))|((idx>=204)&(idx<=207)); n,l,s,_=cv2.connectedComponentsWithStats(s_.astype(np.uint8),connectivity=4)
    if n>1:
        e=near_of(up,l,n); hair=cv2.dilate((up&(idx<=193)).astype(np.uint8),np.ones((3,3),np.uint8))>0
        for i in range(1,n):
            if e[i]>=(.12 if s[i,4]<120 else .4) or (s[i,4]<120 and (hair&(l==i)).any()): q=q|(l==i)
        low_=np.nonzero(up.any(1))[0].max(); y_,x_=np.nonzero(q&(np.arange(on.shape[0])[:,None]<=low_))
        for i in range(1,n): # and the hand at the end of an arm
            if s[i,4]<40 and s[i,1]+s[i,3]-1<=low_+6 and not (q&(l==i)).any():
                y0,x0=np.nonzero(l==i); d=np.sqrt(((x_[:,None]-x0[None])**2+(y_[:,None]-y0[None])**2).min())
                if d<9: q=q|(l==i)
        n,l,s,_=cv2.connectedComponentsWithStats((on&~q).astype(np.uint8),connectivity=8); t_=cv2.dilate(q.astype(np.uint8),np.ones((3,3),np.uint8))>0
        for i in range(1,n):
            if s[i,4]<9 and s[i,1]<=low_+6 and (t_&(l==i)).any(): q=q|(l==i)
    return {'low':q}
SPLIT={53:at_the_dig,201:by_shirt,58:from_above,204:low_and_her,44:brink_alone,71:low_alone,213:before_the_gate,214:before_the_gate,262:side_by_side,164:side_by_side}
ALONE={124:'low'}; WHOLE={124,170}; SPECKS={53}
ROOMS=pickle.load(open(D+'match/seq/rooms.pkl','rb')) if os.path.exists(D+'match/seq/rooms.pkl') else ({},{})
def colours(c):
    "what the numbers look like there: people in plain light, everything else as in its place"
    P=PAL.copy(); r=[q for q in ROOMS[1].get(c,[]) if q in ROOMS[0]]
    if r: q=ROOMS[0][r[0]]; k=np.r_[0:192,240:256]; P[k]=q[k]
    return P
_dark={}
def dark(c,v):
    if c not in _dark: _dark[c]=colours(c).astype(int).sum(1)
    return float(np.median(_dark[c][v]))<110
def near_of(m,l,n,grow=3):
    "for each part of l how much of its edge lies on m"
    k=np.ones((3,3),np.uint8); r=np.zeros(n); 
    for i in range(1,n):
        ys,xs=np.nonzero(l==i); y0,y1,x0,x1=max(0,ys.min()-1),ys.max()+2,max(0,xs.min()-1),xs.max()+2; q=(l[y0:y1,x0:x1]==i).astype(np.uint8); e=(cv2.dilate(q,k)>0)&(q==0); r[i]=(m[y0:y1,x0:x1]&e).sum()/max(1,e.sum())
    return r
def people(px,on,c=0):
    "their pixels: person -> mask; spots of a few pixels in the colours of somebody else are his, and so is what lies all in him"
    R={}; idx=np.where(on,px,0); crew=np.zeros(on.shape,bool)
    for p,a,b in WHO:
        m=((idx>=a)&(idx<b)).astype(np.uint8)
        if m.sum()<24: continue
        n,l,s,_=cv2.connectedComponentsWithStats(m,connectivity=8); big=max(s[1:,4]) if n>1 else 0
        if big<18: continue
        R[p]=m>0
    if len(R)>1:
        for p in list(R):
            if R[p].sum()<70 and max(R[q].sum() for q in R if q!=p)>12*R[p].sum(): del R[p]
    if c in ALONE: R={p:m for p,m in R.items() if p==ALONE[c]} # stone and water have the colours of the others
    if c in SPLIT: R=SPLIT[c](idx,on)
    if c in WHOLE: # what is far from him is not his
        for p in list(R):
            n,l=cv2.connectedComponents(cv2.dilate(R[p].astype(np.uint8),np.ones((5,5),np.uint8)),connectivity=8)
            if n>2: R[p]=R[p]&(l==1+int(np.argmax([(R[p]&(l==j)).sum() for j in range(1,n)])))
    left=on.copy()
    for p in R: left&=~R[p]
    for p in sorted(R,key=lambda p:-R[p].sum()):
        n,l,s,_=cv2.connectedComponentsWithStats(left.astype(np.uint8),connectivity=4)
        if n<2 or n>400: continue
        e=near_of(R[p],l,n); t=R[p].sum()
        for i in range(1,n):
            if e[i]>=.45 and s[i,4]<.35*t: R[p]=R[p]|(l==i); left&=l!=i
            elif p=='maggie' and e[i]>.10 and s[i,4]<.22*t and s[i,1]<np.nonzero(R[p].any(1))[0].min()+7 and dark(c,idx[l==i]): R[p]=R[p]|(l==i); left&=l!=i # her hair
        if len(left[left])>.3*t: # something broad stands right behind them: only what is black there, or in their colours, is hair
            b=left&((colours(c)[idx].astype(int).sum(2)<70)|((idx>=192)&(idx<200))); n,l,s,_=cv2.connectedComponentsWithStats(b.astype(np.uint8),connectivity=8)
            if 1<n<400:
                e=near_of(R[p],l,n); y_,x_=np.nonzero(R[p]); top=y_.min(); t=R[p].sum(); h_=x_[y_<top+9]
                for i in range(1,n):
                    if e[i]>.10 and 3<s[i,4]<.22*t and top-14<s[i,1]<top+7 and s[i,0]+s[i,2]>h_.min()-5 and s[i,0]<h_.max()+6: R[p]=R[p]|(l==i); left&=l!=i
    if c in SPECKS: # a few light spots at the end of a hand
        n,l,s,_=cv2.connectedComponentsWithStats(left.astype(np.uint8),connectivity=8)
        for p in R:
            t_=cv2.dilate(R[p].astype(np.uint8),np.ones((3,3),np.uint8))>0
            for i in range(1,n):
                if s[i,4]<13 and (t_&(l==i)).any(): R[p]=R[p]|(l==i)
    return R
def near_dark(v,on,c):
    "black spots that touch the colours of somebody: hair and lines"
    crew=(v>=192)&(v<240); b=on&~crew&(colours(c)[v].astype(int).sum(2)<70); n,l,s,_=cv2.connectedComponentsWithStats(b.astype(np.uint8),connectivity=8); t=cv2.dilate(crew.astype(np.uint8),np.ones((3,3),np.uint8))>0; r=np.zeros_like(b)
    for i in range(1,min(n,400)):
        if s[i,4]<90 and (t&(l==i)).any(): r|=l==i
    return r
def skin(r):
    "of a drawing, colours not multiplied"
    q=r[...,:3].astype(np.float32); return ((q[...,0]>140)&(q[...,1]>.47*q[...,0])&(q[...,2]>.36*q[...,0])&(q[...,0]-q[...,2]>38)&(q[...,0]-q[...,1]>22)&(r[...,3]>127)).astype(np.uint8)*255
def five(rgba,sk,sx,sy):
    c=cells(rgba,sx,sy); z=np.zeros_like(rgba); z[...,3]=sk; return np.dstack([c,cells(z,sx,sy)[...,3]])
def feats(name,src,person):
    p=D+'match/g_%s_%s.npz'%(person,name); f,k=src
    if os.path.exists(p) and os.path.getmtime(p)>os.path.getmtime(f): z=np.load(p); return z['F'],z['box'],z['I']
    z=np.load(f); Dr=z[k]; I=np.arange(0,len(Dr),{'idle':24,'talk':6,'walk':3,'run':3,'turn':3}.get(name.split('_')[0],1)); F=np.stack([five(np.dstack([(q[...,:3].astype(np.float32)*(q[...,3:]/255.)),q[...,3]]).astype(np.uint8),skin(q),1,1) for q in Dr[I]]).astype(np.float16); np.savez(p,F=F,box=z['box'],I=I); return F,z['box'],I
def mid(f): a=np.abs(f[...,3]); t=max(1e-6,float(a.sum())); return float((a.sum(0)*np.arange(a.shape[1])).sum()/t),float((a.sum(1)*np.arange(a.shape[0])).sum()/t)
class Drawings:
    def __init__(s,person):
        s.person=person; s.C=match.clips(person); s.names=[k for k in s.C if k.split('_')[0] in ('act','idle','walk')]; Z=[feats(k,s.C[k],person) for k in s.names]; s.box=[z[1] for z in Z]; s.idx=[(a,int(n)) for a,z in enumerate(Z) for n in z[2]]; F=np.concatenate([z[0] for z in Z]).astype(np.float32)*np.sqrt(W)[None,None,None]; s.F=F; n=N//2; H=F.reshape(len(F),n,2,n,2,5).mean((2,4)); s.e=(H*H).sum((1,2,3)); s.S=[]; s.E=[]
        for m in (0,1):
            x=H[:,:,::-1] if m else H; s.S.append(np.fft.rfft2(x,axes=(1,2)).astype(np.complex64)); s.E.append(np.fft.rfft2((x*x).sum(3),axes=(1,2)).astype(np.complex64))
    def look(s,rgba,sk,each,hides,keep=60,also=(),skip=()):
        """rgba premultiplied, in pixels of the game; each: pixels of a painting for one of them; hides: masks of the size of rgba and more, where something may be before him: [(mask, x0, y0, cost)]"""
        sx,sy=each*FX,each*FY; O=five(rgba,sk,sx,sy)*np.sqrt(W)[None,None]; n=N//2; o=O.reshape(n,2,n,2,5).mean((1,3)); oe=float((o*o).sum()); fo=np.conj(np.fft.rfft2(o,axes=(0,1)).astype(np.complex64)); L=[]; U=[]
        for name,others,line,cost in hides:
            if not name: U.append((None,None,cost,name)); continue
            big=hidden_cells(name,others,line,sx,sy); u=big.reshape(n,2,n,2).mean((1,3)); U.append((np.conj(np.fft.rfft2(u).astype(np.complex64)),np.conj(np.fft.rfft2(big)),cost,name))
        for m in (0,1):
            S,E=s.S[m],s.E[m]
            for k in range(0,len(S),512):
                c=np.fft.irfft2((S[k:k+512]*fo).sum(3),s=(n,n),axes=(1,2)).reshape(-1,n*n)
                for h,(u,_,cost,_n) in enumerate(U):
                    e=s.e[k:k+512][:,None]; q=0
                    if u is not None: q=np.clip(np.fft.irfft2(E[k:k+512]*u,s=(n,n),axes=(1,2)).reshape(-1,n*n),0,None)
                    d=1-2*c/np.maximum(1e-3,e-q+oe)+(cost[0]+cost[1]*q/e if u is not None else 0); a=d.argmin(1); i=np.arange(len(d)); L.append(np.c_[d[i,a],i+k,np.full(len(i),m),np.full(len(i),h)])
        ox,oy=mid(O); L=np.concatenate(L); L=L[L[:,0].argsort()]; must=set()
        for c_,n_,m_ in also:
            if c_ in s.names: a=s.names.index(c_); near_=[(abs(v-n_),j) for j,(b,v) in enumerate(s.idx) if b==a]; must.add((min(near_)[1],int(m_)))
        if must: k_=np.array([(int(q[1]),int(q[2])) in must for q in L]); L=np.concatenate([L[k_],L[~k_]]); keep+=int(k_.sum())
        R=[]; done=0; fO=np.conj(np.fft.rfft2(O,axes=(0,1))); Oe=float((O*O).sum()); per=collections.Counter()
        for d,j,m,h in L:
            j,m,h=int(j),int(m),int(h); a,num=s.idx[j]
            if any(t in s.names[a] for t in skip): continue
            if (j,m) in must and done<len(must)*len(U): done+=1
            elif per[a,m]>=6: continue # not the same movement again and again
            else: per[a,m]+=1
            f=s.F[j][:,::-1] if m else s.F[j]; c=np.fft.irfft2((np.fft.rfft2(f,axes=(0,1))*fO).sum(2),s=(N,N)); e=float((f*f).sum()); q=0; u,big,cost,name=U[h]
            if big is not None: q=np.clip(np.fft.irfft2(np.fft.rfft2((f*f).sum(2))*big,s=(N,N)),0,None)
            z=1-2*c/np.maximum(1e-3,e-q+Oe)+(cost[0]+cost[1]*q/e if big is not None else 0); k=int(z.argmin()); y,x=k//N,k%N
            def top(l,t,r): e_=l-2*t+r; return 0. if abs(e_)<1e-9 else float(np.clip(.5*(l-r)/e_,-.5,.5))
            fx=top(z[y,(x-1)%N],z[y,x],z[y,(x+1)%N]); fy=top(z[(y-1)%N,x],z[y,x],z[(y+1)%N,x]); cx,cy=mid(f); yy=y+N*round((cy-oy-y)/N); xx=x+N*round((cx-ox-x)/N); box=s.box[a]; gx,gy=-box[0],-box[1]; gx=N*CELL-gx if m else gx; hid=float(q[y,x]/e) if big is not None else 0.
            R.append((float(z[y,x]),s.names[a],num,bool(m),float(gx-(xx+fx)*CELL)/sx,float(gy-(yy+fy)*CELL)/sy,hid,name if hid>.03 else ''))
            if len(R)>=keep: break
        return sorted(R)
def scene(R,c): return [(k,v) for (cc,k),v in R.items() if cc==c]
def hides_of(P_,p,on):
    "what he may be covered by: (name, the others in the picture, first line below him, cost)"
    h,w=on.shape; H=[('',None,0,(0,0))]; others=np.zeros((h,w),bool)
    for q in P_:
        if q!=p: others|=P_[q]
    if others.any(): H.append(('others',others,0,(0,.10)))
    rows=np.nonzero(P_[p].any(1))[0]; H.append(('below',others if others.any() else None,int(rows.max())+1,(.03,.20)))
    if rows.max()-rows.min()<52: H.append(('above',others if others.any() else None,int(rows.min()),(.04,.20)))
    return H
def hidden_cells(name,others,line,sx,sy):
    big=np.zeros((N,N),np.float32)
    if others is not None: h,w=others.shape; a=cv2.resize(others.astype(np.float32),(max(1,int(round(w*sx/CELL))),max(1,int(round(h*sy/CELL)))),interpolation=cv2.INTER_AREA); hh,ww=min(N,a.shape[0]),min(N,a.shape[1]); big[:hh,:ww]=a[:hh,:ww]
    at=line*sy/CELL
    if name=='below': i=min(N-1,int(at)); big[i+1:min(N,i+60)]=1; big[i]=np.maximum(big[i],1-(at-i))
    if name=='above': big[N-44:]=1; i=int(at); big[:i]=1; big[i]=np.maximum(big[i],at-i)
    return big
def run(dump,costumes,who=None,now=None):
    R=ridge.pictures(dump); S=sizes(); Dr={}
    COL={}; got={c:{} for c in costumes}
    for p,_,_ in WHO:
        if who and p!=who: continue
        d=None; memo={}
        for c in costumes:
            t0=time.time(); n=0; each=SCALE.get((c,p),S.get((c,p))) or next((S[c,q] for q in ('low','brink','maggie') if (c,q) in S),8.)
            only=set(played(c))
            for k,(x,y,px,on) in scene(R,c):
                if only and k not in only: continue
                P_=people(px,on,c); PC=COL.setdefault(c,colours(c))
                if p not in P_: continue
                if d is None: d=Drawings(p); print(p,len(d.idx),"drawings",flush=True)
                m=P_[p]; ys,xs=np.nonzero(m); y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1; key=(x1-x0,y1-y0,CLS[px[y0:y1,x0:x1]].tobytes(),m[y0:y1,x0:x1].tobytes(),round(each,2))
                if key not in memo:
                    a=np.zeros((y1-y0,x1-x0,4),np.uint8); q=m[y0:y1,x0:x1]; a[...,:3][q]=PC[px[y0:y1,x0:x1]][q]; a[...,3][q]=255; Q={r:v[y0:y1,x0:x1] for r,v in P_.items()}; memo[key]=d.look(a,((CLS[px[y0:y1,x0:x1]]==1)&q).astype(np.uint8)*255,each,hides_of(Q,p,on[y0:y1,x0:x1]),also=now(c,k,p) if now else (),skip=() if c in SHOVELS else ('shovel',)); n+=1
                got[c].setdefault(k,{})[p]=(x+x0,y+y0,each,memo[key])
            if n: print(c,p,n,'pictures','each %.2f'%each,'%d s'%(time.time()-t0),flush=True)
            if got[c]: pickle.dump(got[c],open(OUT+('%d.pkl'%c if not who else '%d.%s.pkl'%(c,who)),'wb'))
def turned(p,clip,n,m,spin):
    "a drawing as it is seen: mirrored, and turned by so many degrees around his hips; and where its corner is from the ground below him"
    f,k=match.clips(p)[clip]; z=np.load(f); a,b=z[k][n],z['box']; J=z[k.replace('D','J')][n]; h=(J[23,:2]+J[24,:2])/2; s=-1 if m else 1; h=np.array([s*h[0],h[1]]); w_,h_=a.shape[1],a.shape[0]; R=cv2.getRotationMatrix2D((float(h[0]),float(h[1])),-spin,1)
    A=np.float32([[s,0,s*b[0]],[0,1,b[1]]]); M=(R@np.vstack([A,[0,0,1]])).astype(np.float32); c=(M@np.array([[0,w_,0,w_],[0,0,h_,h_],[1,1,1,1]])); x0,y0=np.floor(c.min(1)).astype(int); x1,y1=np.ceil(c.max(1)).astype(int); M[:,2]-=[x0,y0]
    q=a.astype(np.float32); q=np.dstack([q[...,:3]*q[...,3:]/255,q[...,3]]); r=cv2.warpAffine(q,M,(x1-x0,y1-y0),flags=cv2.INTER_LINEAR); al=np.maximum(r[...,3:],1); return np.dstack([np.clip(r[...,:3]*255/al,0,255),r[...,3]]).astype(np.uint8),(int(x0),int(y0))
_d={}
def place(c,k,p,px,on,x,y,each,clip,n,m,how=None,spin=0):
    "where he stands in this picture if it is this drawing"
    if p not in _d: _d[p]=(match.clips(p),{})
    C,F=_d[p]
    if clip not in F: F[clip]=feats(clip,C[clip],p)
    f,box,I=F[clip]; j=int(np.abs(I-n).argmin()); f=f[j].astype(np.float32)*np.sqrt(W)[None,None]; f=f[:,::-1] if m else f
    if spin: # the drawing itself, turned; its ground point goes with it
        d_,b_=turned(p,clip,int(I[j]),m,spin); box=b_; f=five(np.dstack([(d_[...,:3].astype(np.float32)*(d_[...,3:]/255.)),d_[...,3]]).astype(np.uint8),skin(d_),1,1)*np.sqrt(W)[None,None]
    if how=='head': px,on,f=px.copy(),on.copy(),f.copy()
    if how in ('feet','legs'): f=f.copy(); g_=np.nonzero(f[...,3].max(1)>.3)[0]; f[:max(0,int(g_.max()-(14 if how=='feet' else 34)*each*FY/CELL))]=0
    P_=people(px,on,c); q=P_[p]
    if how=='head': t=np.nonzero(q.any(1))[0].min(); q=q.copy(); q[t+20:]=False; P_={p:q}; t=int(np.nonzero(f[...,3].max(1)>.3)[0].min()); f[t+int(round(20*each*FY/CELL)):]=0
    if how in ('feet','legs'): t=np.nonzero(q.any(1))[0].max(); q=q.copy(); q[:max(0,t-(14 if how=='feet' else 34))]=False; P_={p:q}
    ys,xs=np.nonzero(q); y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1; a=np.zeros((y1-y0,x1-x0,4),np.uint8); g=q[y0:y1,x0:x1]; a[...,:3][g]=colours(c)[px[y0:y1,x0:x1]][g]; a[...,3][g]=255; sx,sy=each*FX,each*FY
    O=five(a,((CLS[px[y0:y1,x0:x1]]==1)&g).astype(np.uint8)*255,sx,sy)*np.sqrt(W)[None,None]; fO=np.conj(np.fft.rfft2(O,axes=(0,1))); Oe=float((O*O).sum()); e=float((f*f).sum()); cor=np.fft.irfft2((np.fft.rfft2(f,axes=(0,1))*fO).sum(2),s=(N,N)); best=None; H=hides_of({r:v[y0:y1,x0:x1] for r,v in P_.items()},p,on[y0:y1,x0:x1])
    if c in WHOLE: H=[h_ for h_ in H if h_[0]!='below']
    for name,others,line,cost in H:
        if how in ('head','feet','legs') and name: continue
        v=0
        if name: v=np.clip(np.fft.irfft2(np.fft.rfft2((f*f).sum(2))*np.conj(np.fft.rfft2(hidden_cells(name,others,line,sx,sy))),s=(N,N)),0,None)
        z=1-2*cor/np.maximum(1e-3,e-v+Oe)+(cost[0]+cost[1]*v/e if name else 0); i=int(z.argmin()); Y,X=i//N,i%N
        if best is None or z[Y,X]<best[0]: best=(float(z[Y,X]),X,Y,float(v[Y,X]/e) if name else 0.,name)
    d,X,Y,hid,h=best; cx,cy=mid(f); ox,oy=mid(O); yy=Y+N*round((cy-oy-Y)/N); xx=X+N*round((cx-ox-X)/N); gx,gy=-box[0],-box[1]; gx=N*CELL-gx if m and not spin else gx; return (d,clip,int(I[j]) if clip.startswith('act') else n,bool(m),float(gx-xx*CELL)/sx+x+x0,float(gy-yy*CELL)/sy+y+y0,hid,h if hid>.03 else '')
def between(a,b,gap=1.):
    "what it costs to go from one drawing to another"
    (d,c,n,m,gx,gy,hid,h),(d2,c2,n2,m2,gx2,gy2,hid2,h2)=a,b; r=.003*max(0,abs(gx-gx2)+abs(gy-gy2)-3)
    if c==c2 and m==m2: r+=min(.05,.0011*abs(n-n2))
    else: r+=.07+(.03 if m!=m2 else 0)+(.02 if c.split('_')[-1][:4]!=c2.split('_')[-1][:4] else 0)
    return r*gap+(.02 if h!=h2 and 'others' not in (h,h2) else 0)
REAL=D+'match/seq/real.txt' # what the scripts of the game really play, picture by picture
# Scenes that go on more slowly than in 1995: (scene, animation) -> from picture a to b everything takes so many times as long. They climb, bend down and turn round as they were drawn, and not three times as fast.
# The game does the same with the same numbers, see Actor::rmPace(): python3 seq.py pace remaster_pace.inc
SLOWER={(58,6):((1,37,2),(49,58,2),(61,68,2)),(34,8):((0,27,1.6),(28,92,1.5)),(34,9):((0,27,1.6),(93,120,1.5)),(34,7):((0,27,1.6),(28,55,1.5)),(34,6):((0,27,1.6),(121,126,2)),
 (20,6):((0,7,2),),(45,6):((0,14,1.5,'s'),),(46,6):((0,14,1.5),),(53,6):((6,16,1.5),(107,113,1.8)),(69,6):((8,19,1.6),),(71,6):((103,106,1.6),(107,109,3.),(110,116,1.6),(117,119,3.)),(71,10):((12,17,1.4),(18,23,1.8),(50,54,2.4)),(71,9):((73,78,2.2),(79,83,2.2),(84,84,9.)),(174,13):((19,29,1.4),),(214,6):((57,70,1.35),(71,73,2.)),(77,6):((8,14,3.),(15,25,1.5),(26,29,3.),(36,38,3.2),(39,39,5.),(40,41,3.2),(56,59,2.4)),(126,10):((36,46,1.4),(55,55,4.5),(56,56,3.5),(57,57,9.),(58,58,9.),(59,59,2.),(60,60,5.),(61,61,2.5),(62,62,9.),(63,63,6.),(64,65,2.)),(178,12):((210,221,2.2),),(178,9):((155,161,2.),),(178,6):((3,8,1.4),(9,15,2.4)),(203,6):((6,8,1.5),(9,13,2.8)),(203,8):((22,28,1.7),),(100,6):((3,13,1.3),),(100,4):((52,62,1.3),),(100,5):((52,62,1.3),),(100,11):((52,62,1.3),),
 (126,6):((0,11,1.5),(12,14,2.),(21,24,1.6)),(164,6):((44,56,2),),(164,7):((0,14,2),(15,31,1.8)),(262,6):((23,37,2),(38,54,1.8)),(262,7):((5,9,1.2),(10,14,2.)),(263,6):((16,28,2),),(201,6):((9,19,1.7),),(260,6):((0,11,2),(13,23,2)),
 (8,6):((0,10,1.8),(11,22,1.2)),(8,10):((35,40,1.6),(41,43,2.6),(44,47,1.6)),(38,6):((0,12,1.6),),(38,7):((0,10,1.6),)}
if os.path.exists('/home/claude/work/drawn/match/gentler.json'): # what gentler.py has worked out besides: nobody has to be faster than he looks good
    import json
    SLOWER.update({tuple(map(int,k.split('_'))):tuple(map(tuple,v)) for k,v in json.load(open('/home/claude/work/drawn/match/gentler.json')).items()})
def steps_(c,a,L,K):
    "the same, counted in steps of the game: one for each tenth of a second that it shows a picture"
    r=[[x,y,f] for x,y,f,*q in SLOWER.get((c,a),()) if q]; i=0 # these are steps already
    if r: return r
    for k,n in L:
        f=next((f for x,y,f in SLOWER.get((c,a),()) if k in K and x<=K[k]<=y),1)
        if f!=1 and n<20:
            if r and r[-1][1]==i and r[-1][2]==f: r[-1][1]=i+n
            else: r.append([i,i+n,f])
        i+=n
    return r
def last(f,i): return int((i+1)*f+1e-6)-int(i*f+1e-6)
SLOW={}; RAW={}
def slowed(c,a,L,K):
    if (c,a) not in SLOWER: return L
    T=steps_(c,a,L,K) or SLOW.get((c,a),[]); SLOW.setdefault((c,a),T) if len(T)>=len(SLOW.get((c,a),())) else 0; o=[]; i=0 # (the game knows only the steps, whichever way he looks)
    for k,n in L: o.append((k,sum(next((last(f,j-x) for x,y,f in T if x<=j<y),1) for j in range(i,i+n)))); i+=n
    return o
def numbers(c,rows):
    "picture -> its number, see played()"
    K={}
    for r,a,d,L in rows:
        for k,n in L:
            if k and k not in K: K[k]=len(K)
    return K
def real():
    "costume -> [(row, animation, direction, [(picture, how long)])]"
    R=collections.defaultdict(list)
    for l in open(REAL) if os.path.exists(REAL) else ():
        q=l.split()
        if len(q)<5 or q[3]=='-': continue
        R[int(q[1])].append((int(q[0]),int(q[2]),int(q[3]),[(int(x.split('*')[0]),int(x.split('*')[1])) for x in q[4:]]))
    for c in R:
        for r,a,d,L in R[c]: RAW.setdefault((c,a),L)
    for c in {c for c,_ in SLOWER} & set(R):
        K=numbers(c,R[c])
        R[c]=[(r,a,d,slowed(c,a,L,K)) for r,a,d,L in R[c]]
    for c in R: R[c]=[(r,a,d,[x for x in L if x[0]]) for r,a,d,L in R[c]]
    return R
def pace(c,a,i):
    "how many tenths of a second step i of this animation lasts"
    if not SLOW: real()
    return next((last(f,i-x) for x,y,f in SLOW.get((c,a),()) if x<=i<y),1)
def circle(L):
    "what goes on for ever: (step from which it comes again and again, how many steps that takes), or None"
    S=[k for k,n in L for _ in range(n)]
    if len(S)<1200: return None
    for p in range(2,400):
        i=len(S)-p-1
        while i>=0 and S[i]==S[i+p]: i-=1
        if i+1<len(S)-3*p and i<600: return i+1,p
    return None
def pace_table(out):
    """for the engine: scene, animation, from which step it goes round for ever and how many steps that takes (0: it does not), how many steps, and how long each of them lasts.
    Here everything is counted in tenths of a second, and that is how people were drawn and looked at. The game takes twelve steps in a second: so there it is 1.2 times as many"""
    real(); O=[]; n_=0; C={int(l.split()[1].split('_')[0]) for l in open('/home/claude/work/crew/all.txt') if l[0]=='S'}; D='0123456789abcdefghijklmnopqrstuvwxyz'
    for (c,a),L in sorted(RAW.items()):
        if c not in C or (len({k for k,_ in L if k})<2 and (c,a) not in SLOW): continue
        q=circle(L); N=q[0]+q[1] if q else sum(n for _,n in L[:-1])+min(L[-1][1],14); t=0; w=''
        for i in range(N): m=pace(c,a,i); w+=D[min(35,int(1.2*(t+m)+.5)-int(1.2*t+.5))]; t+=m
        if q: print('%d_%d goes round from step %d, every %d steps'%(c,a,*q))
        O.append('\t{ %d, %d, %d, %d, %d, "%s" },\n'%((c,a)+(q or (0,0))+(N,w))); n_+=N
    open(out,'w').write('// Written by tools/takes/seq.py pace, see SLOWER and gentler.py there\n'+''.join(O)); print(len(O),'animations,',n_,'steps')
_real=None
def played(c):
    "the pictures of a scene that are really seen, in their order"
    global _real
    if _real is None: _real=real()
    K=[]; have=set()
    for r,a,d,L in _real.get(c,[]):
        for k,n in L:
            if k not in have: have.add(k); K.append(k)
    return K
from edits import FIX,OLD,NOT,ONLY,HOLE,LINE,SIZE,WHOLE,SPOT,GRIP,SUNK
NOW=None # what is shown until now, see audit.py
def track(c,p,L,weight=1.):
    "L: [(key, x, y, each, best)] in the order of the scene -> the drawing for each of them"
    X=[]
    for i,(k,x,y,e,b) in enumerate(L):
        q=[(d,cl,n,m,x+gx,y+gy,hid,h) for d,cl,n,m,gx,gy,hid,h in b if cl.split('_')[0] in ('act','idle','walk') and not (c not in SHOVELS and 'shovel' in cl) and not any(t in cl for t in NOT.get((c,p),()))]; X.append([v for v in q if v[7]!='below'] or q if c in WHOLE else q)
    C=[np.array([q[0]*weight for q in X[0]])]; B=[]
    for i in range(1,len(X)):
        t=np.array([[between(a,b) for a in X[i-1]] for b in X[i]])+C[-1][None]; B.append(t.argmin(1)); C.append(t.min(1)+np.array([q[0]*weight for q in X[i]]))
    j=int(C[-1].argmin()); r=[j]
    for i in range(len(X)-1,0,-1): j=int(B[i-1][j]); r.append(j)
    return [X[i][j] for i,j in enumerate(r[::-1])]
def large(c,K,i,p):
    "pixels of a painting for one of the game, as large as he is painted in this picture or in the nearest one that has him"
    if not NOW: return None
    if (c,p) not in _large: _large[c,p]=[(j,8/NOW.parts(c,k)[0][p][8][3]) for j,k in enumerate(K) if NOW.pose(c,k)[1] and p in NOW.parts(c,k)[0]]
    L=_large[c,p]; return min(L,key=lambda q:abs(q[0]-i))[1] if L else None
_large={}
def chosen(c,dump=None):
    "picture -> person -> the drawing: (how far, clip, number, mirrored, x, y of the ground below him, hidden, how)"
    G=pickle.load(open(OUT+'%d.pkl'%c,'rb')) if os.path.exists(OUT+'%d.pkl'%c) else {}; R=collections.defaultdict(dict); K=list(G)
    if dump is not None: K=[k for k,_ in scene(dump,c)]; there=set(K); K=[k for k in played(c) if k in there] or K
    for p,_,_ in WHO:
        L=[(k,)+G[k][p] for k in K if p in G.get(k,{}) and G[k][p][3]]
        if not L: continue
        for (k,*_),q in zip(L,track(c,p,L)): R[k][p]=q
    if dump is None: return R,K,G
    S_=dict(scene(dump,c))
    for p,_,_ in WHO:
        fix=FIX.get((c,p),{}); old=OLD.get((c,p),())
        for i,k in enumerate(K):
            if i in fix:
                R[k].pop(p,None)
                if fix[i] is None: continue
                how=fix[i][-1] if isinstance(fix[i][-1],dict) else {}; fx=fix[i][:-1] if how else fix[i]; cl,n,m=fx[:3]; bx,by,px,on=S_[k]; cl=cl if cl.split('_')[0] in ('act','idle','walk','run') else 'act_%s_%s'%({'maggie':'mag'}.get(p,p),cl); e=large(c,K,i,p) or SCALE.get((c,p)) or next((G[q][r][2] for q in G for r in G[q] if r==p),None) or next((G[q][r][2] for q in G for r in G[q]),8.); e=8/float(np.interp(i,*zip(*SIZE[c,p]))) if (c,p) in SIZE else e; e/=how.get('size',1.); G.setdefault(k,{})[p]=(0,0,e,G.get(k,{}).get(p,(0,0,0,[]))[3])
                if len(fx)==4: # where he stood in other pictures: one of them, or on the way from one to the other
                    i0,i1,t=(tuple(fx[3])+(0,0))[:3] if len(fx[3])>2 else (fx[3][0],fx[3][0],0); q0,q1=[NOW.parts(c,K[j])[0][p] for j in (i0,i1)]; R[k][p]=(0.,cl,n,m,q0[4]+(q1[4]-q0[4])*t,q0[5]+(q1[5]-q0[5])*t,0.,'')
                elif len(fx)>4: R[k][p]=(0.,cl,n,m,fx[3],fx[4],0.,'')
                elif p in people(px,on,c): R[k][p]=place(c,k,p,px,on,bx,by,e,cl,n,m,how.get('by') or ('head' if i in HOLE.get((c,p),()) else None),how.get('spin',0))
                if len(fx)>4 and how.get('seen') and p in people(px,on,c): R[k][p]=R[k][p][:6]+tuple(place(c,k,p,px,on,bx,by,e,cl,n,m)[6:8]) # who stands in front of him, or the edge that he is behind, is as the game shows it
                if p not in R[k]: continue
                if how.get('spin'): SPIN[tuple(R[k][p][:6])]=how['spin']
                if how.get('above'): q=list(R[k][p]); q[6]=max(q[6],.1); q[7]='above' if how['above'] is True else ('above',float(how['above'])); R[k][p]=tuple(q) # the edge of the ceiling hides whatever is higher than what the game shows of him
                if 'rim' in how: y_=how['rim']; R[k][p]=tuple(R[k][p][:8])+(y_ if callable(y_) else (lambda x,y_=y_:y_),) # he stands behind something with a level edge
                elif c in LINE and len(fx)<4:
                    q=NOW.parts(c,k)[0].get(p)
                    if q and q[9]: R[k][p]=tuple(R[k][p][:8])+(q[9],)
            elif i in old:
                R[k].pop(p,None); q=NOW.parts(c,k)[0].get(p) if NOW else None
                if q: R[k][p]=q; G.setdefault(k,{}).setdefault(p,(0,0,8/q[8][3],[]))
        for i,(j,dx,dy,w) in SUNK.get((c,p),{}).items():
            q=NOW.parts(c,K[j])[0].get(p) if NOW else None
            if q: a,X,Y,s_,f,_=q[8]; R[K[i]][p]=tuple(q[:4])+(q[4]+dx,q[5]+dy)+tuple(q[6:8])+((a,X+dx,Y+dy,s_,f,max(1,int(round((w-Y-dy)*8)))),)+tuple(q[9:]); G.setdefault(K[i],{}).setdefault(p,(0,0,8/q[8][3],[]))
    steady(c,R,K,S_)
    for (c_,p),(lo,hi) in GRIP.items():
        if c_==c: grip(c,p,lo,hi,R,K,G,S_)
    return R,K,G
def front(p,q,each):
    "the end of his arm that is farther to the left, from where he stands, in pixels of the game"
    k=(p,)+tuple(q[1:4])+(SPIN.get(tuple(q[:6]),0),)
    if k not in _hand:
        a,b=turned(p,q[1],q[2],q[3],k[4]) if k[4] else drawn(p,q[1],q[2])
        if q[3] and not k[4]: a=a[:,::-1]; b=(-(b[0]+a.shape[1]),b[1])
        al=a[...,3]>128; ys=np.nonzero(al.any(1))[0]; s=skin(a)>128; s[:ys[0]+int(.24*(ys[-1]-ys[0]))]=False; n,l,st,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(s.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))); P=[]
        for i in range(1,n):
            v,u=np.nonzero(l==i)
            if len(v)>=250: w=v>=np.percentile(v,86); P.append((len(v),float(u[w].mean()+b[0]),float(v[w].mean()+b[1]-6)))
        P=sorted(P)[-2:]; _hand[k]=min((x,y) for _,x,y in P) if P else None
    h=_hand[k]; return None if h is None else (h[0]/(each*FX),h[1]/(each*FY))
_hand={}
def grip(c,p,lo,hi,R,K,G,S_):
    "he is moved up or down until his hand is on the pole that the game shows"
    E={}
    for i in range(lo,min(hi+1,len(K))):
        k=K[i]; q=R[k].get(p); h=front(p,q,G[k][p][2]) if q else None
        if h is None: continue
        x,y,px,on=S_[k]; z=on.copy()
        for m in people(px,on,c).values(): z&=~m
        P=[(x+u,y+(v[0]+v[-1])/2) for u in range(z.shape[1]) for v in [np.nonzero(z[:,u])[0]] if len(v) and v[-1]-v[0]<9]
        if len(P)<16: continue
        P=np.array(P,float); hx,hy=q[4]+h[0],q[5]+h[1]; j=np.argsort(np.abs(P[:,0]-hx))[:16]; f=np.polyfit(P[j,0],P[j,1],1); E[i]=float(np.polyval(f,hx)-hy)
    if not E: return
    I=np.array(sorted(E)); V=np.clip(np.array([E[i] for i in I])*.85,-4.,6.); from scipy.ndimage import gaussian_filter1d as gf; V=gf(V,1.6,mode='nearest')
    for i,v in zip(I,V):
        q=R[K[i]][p]; n=q[:5]+(float(q[5]+v),)+tuple(q[6:])
        if tuple(q[:6]) in SPIN: SPIN[tuple(n[:6])]=SPIN[tuple(q[:6])]
        R[K[i]][p]=n
def steady(c,R,K,S_):
    "nobody hops: as long as a movement goes on and the one of the game stays where he is, his place goes on as well"
    O={}
    for k in K:
        x,y,px,on=S_[k]
        for p,m in people(px,on,c).items():
            r=np.nonzero(m.sum(1)>=2)[0]
            if p in R[k] and len(r): v,u=np.nonzero(m); O[k,p]=(np.array([x+np.nonzero(m[r[0]:r[0]+6].any(0))[0].mean(),y+r[0]],float),np.array([x+u.mean(),y+v.mean()]))
    beside={}
    for r,a,d,L in real().get(c,[]):
        L=[k for k,_ in L if k in S_]
        for k0,k1 in zip(L,L[1:]):
            if k0!=k1: beside.setdefault(k1,[set(),set()])[0].add(k0); beside.setdefault(k0,[set(),set()])[1].add(k1)
    for p,_,_ in WHO:
        by_hand={i for i,f in FIX.get((c,p),{}).items() if f and len([v for v in f if not isinstance(v,dict)])>4}
        P={k:np.array(R[k][p][4:6],float) for k in K if p in R[k] and (k,p) in O}; P0=dict(P)
        near=lambda j,k:j in P and k in P and R[j][p][1]==R[k][p][1] and R[j][p][3]==R[k][p][3] and abs(R[j][p][2]-R[k][p][2])<=5
        def moved(j,k): a,b=O[k,p][0]-O[j,p][0],O[k,p][1]-O[j,p][1]; return a if abs(a).sum()<abs(b).sum() else b
        for _ in range(6):
            new={}
            for i,k in enumerate(K):
                if k not in P or i in by_hand or k not in beside: continue
                T=[[P[j]+moved(j,k) for j in js if near(j,k)] for js in beside[k]]
                if not T[0] or not T[1]: continue
                own=[np.mean([P[j] for j in js if near(j,k)],0) for js in beside[k]]; e=min([(np.mean(T[0],0)+np.mean(T[1],0))/2-P[k],(own[0]+own[1])/2-P[k]],key=lambda v:np.hypot(*v)) # with the one of the game, or without him: whatever takes less
                if np.hypot(*e)>2.5: new[k]=P[k]+.7*e
            P.update(new)
            if not new: break
        # The feet stay on the ground: as long as those of the game do, his are on one and the same line, whatever of him is lowest in the drawing
        low={}
        for k in P:
            x,y,px,on=S_[k]; m=people(px,on,c)[p]; r=np.nonzero(m.sum(1)>=2)[0]
            if m.sum()>150 and len(r) and (R[k][p][7]=='old' or (R[k][p][7]=='' and R[k][p][6]<.03 and len(R[k][p])<9)): low[k]=y+r[-1]
        group={k:k for k in low}
        def head(k):
            while group[k]!=k: k=group[k]
            return k
        for k1 in low:
            for k0 in beside.get(k1,[(),()])[0]:
                if k0 in low and abs(low[k0]-low[k1])<=1: group[head(k0)]=head(k1)
        for g in {head(k) for k in low}:
            K_=sorted((k for k in low if head(k)==g),key=K.index); line=float(np.median([low[k] for k in K_])); at={k:(low[k] if abs(low[k]-line)>1.5 else line) for k in K_}; fixed={k for k in K_ if R[k][p][7]=='old' or K.index(k) in by_hand}; new={}
            for k in K_: # where it changes for good he goes along with it
                i=K.index(k); W_=[q for q in K_ if abs(K.index(q)-i)<=3]; W_=[q for q in W_ if q in fixed] or W_; new[k]=float(np.median([P[q][1]-at[q] for q in W_]))
            for k in K_:
                if k not in fixed: P[k]=np.array([P[k][0],at[k]+new[k]])
        order=[k for k in K if k in P] # whoever is behind somebody else for a while stands where he did before and does after that
        for i,k in enumerate(order):
            if k in low or R[k][p][7]!='others' or K.index(k) in by_hand: continue
            a=next((q for q in order[max(0,i-9):i][::-1] if q in low),None); b=next((q for q in order[i+1:i+10] if q in low),None)
            if a is not None and b is not None and abs(P[a][1]-P[b][1])<3: P[k]=np.array([P[k][0],(P[a][1]+P[b][1])/2])
        if c in SPOT:
            for k in P:
                x,y,px,on=S_[k]
                if abs(y+on.shape[0]-1-SPOT[c][1])<6: P[k]=np.array(SPOT[c],float)
        for k in P:
            if np.hypot(*(P[k]-P0[k]))>.5:
                q=R[k][p]; n=q[:4]+(float(P[k][0]),float(P[k][1]))+tuple(q[6:])
                if tuple(q[:6]) in SPIN: SPIN[tuple(n[:6])]=SPIN[tuple(q[:6])]
                R[k][p]=n
SPIN={} # what is turned: the first six of its description -> degrees
_z={}
def drawn(person,clip,n):
    if (person,clip) not in _z:
        if len(_z)>14: _z.pop(next(iter(_z)))
        f,k=match.clips(person)[clip]; z=np.load(f); _z[person,clip]=(z[k],z['box'])
    D_,b=_z[person,clip]; return D_[n],b
def put(f,person,q,each,X0,Y0,K,rim=None):
    "lays the drawing on f, K pixels for one of the game, its corner at X0, Y0 of the game"
    d,cl,n,m,gx,gy,hid,h=q[:8]; sp=SPIN.get(tuple(q[:6]),0); a,b=turned(person,cl,n,m,sp) if sp else drawn(person,cl,n); m=m and not sp; a=a.astype(np.float32); a=np.dstack([a[...,:3]*a[...,3:]/255,a[...,3]]); kx,ky=K/(each*FX),K/(each*FY); s=-1 if m else 1; M=np.float32([[s*kx,0,(gx-X0)*K+s*b[0]*kx],[0,ky,(gy-Y0)*K+b[1]*ky]]); a=cv2.GaussianBlur(a,(0,0),.42/kx); r=cv2.warpAffine(a,M,(f.shape[1],f.shape[0]),flags=cv2.INTER_LINEAR)
    if callable(rim):
        for u in range(r.shape[1]): r[max(0,int((rim(u/K+X0)-Y0)*K)):,u]=0
    elif rim is not None: r[int((rim-Y0)*K):]=0
    f[:]=f*(1-r[...,3:]/255)+r[...,[2,1,0]]
def sheet(dump,c,out,K=2,W_=1900,lo=0,hi=10**6,order=('maggie','brink','low'),now=None):
    R=ridge.pictures(dump); S=dict(scene(R,c)); T=[]; PC=colours(c)
    if now: keys=[k for k in played(c) or list(S) if k in S]; Q={k:now.parts(c,k)[0] for k in keys}; e_={(c_,p):v for (c_,p),v in sizes().items() if c_==c}; G={k:{p:(0,0,8/Q[k][p][8][3]) for p in Q[k]} for k in keys}
    else:
        Q,keys,G=chosen(c,R); import poses; poses.cutline(c,Q,keys,G,S); first=poses.ranks(c,Q,keys,G,S)
    for i,k in enumerate(keys):
        if not lo<=i<hi or i%int(os.environ.get('EVERY','1')): continue
        x,y,px,on=S[k]; h,w=on.shape; X0,Y0,X1,Y1=x-6,y-6,x+w+6,y+h+6; W2,H2=X1-X0,Y1-Y0; g=np.zeros((H2,W2,3),np.uint8)+70; q=PC[px][...,::-1]; g[6:6+h,6:6+w][on]=q[on]; g=cv2.resize(g,None,fx=K,fy=K,interpolation=cv2.INTER_NEAREST); f=np.zeros((H2*K,W2*K,3),np.float32)+60; tx=[]
        for p in order if now or len(Q[k])<2 else first[k]: # as in the data
            if p in Q[k]:
                z=Q[k][p]; put(f,p,z,G[k][p][2],X0,Y0,K,z[9] if len(z)>9 else z[8] if len(z)==9 else None if z[7]!='below' or z[6]<.03 or p not in people(px,on,c) else G[k][p][1]+1+int(np.nonzero(people(px,on,c)[p].any(1))[0].max())-int(np.nonzero(people(px,on,c)[p].any(1))[0].min())); tx.append('%s %.2f %s#%d%s%s'%(p[0],z[0],z[1].replace('act_','').replace('low_','').replace('brink_','').replace('mag_',''),z[2],'m' if z[3] else '','' if z[6]<.03 else ' h%.1f'%z[6]))
        z=on.copy()
        for m in people(px,on,c).values(): z&=~m
        z=cv2.resize(np.pad(z,6).astype(np.uint8),None,fx=K,fy=K,interpolation=cv2.INTER_NEAREST)>0; f[z]=g[z] # what else is there: in his hands, or thin
        t=np.ascontiguousarray(np.hstack([g,f.clip(0,255).astype(np.uint8)])); t=np.pad(t,((10*len(tx)+10,0),(0,max(0,118-t.shape[1])),(0,0))); cv2.putText(t,'%d'%i,(1,9),0,.36,(255,255,255),1)
        for j,s in enumerate(tx): cv2.putText(t,s,(1,19+10*j),0,.32,(200,255,200),1)
        T.append(t)
    rows=[]; row=[]; w=0
    for t in T:
        if w+t.shape[1]+4>W_ and row: rows.append(row); row=[]; w=0
        row.append(t); w+=t.shape[1]+4
    rows.append(row); im=[]
    for r in rows: h=max(t.shape[0] for t in r)+3; z=np.hstack([np.pad(t,((0,h-t.shape[0]),(0,4),(0,0))) for t in r]); im.append(np.pad(z,((0,0),(0,max(0,W_-z.shape[1])),(0,0)))[:,:max(W_,z.shape[1])])
    w=max(i.shape[1] for i in im); im=np.vstack([np.pad(i,((0,0),(0,w-i.shape[1]),(0,0))) for i in im]); cv2.imwrite(out,im,[1,88] if out.endswith('jpg') else []); print(out,im.shape,len(T),'of',len(keys))
if __name__=='__main__':
    if sys.argv[1]=='match': run(sys.argv[2],[int(c) for c in sys.argv[3:]])
    if sys.argv[1]=='pace': pace_table(sys.argv[2]); sys.exit()
    if sys.argv[1]=='now': import audit; sheet(sys.argv[2],int(sys.argv[3]),sys.argv[4],*[int(v) for v in sys.argv[5:]],now=audit.Now(sys.argv[2],D+'match/suits.mid'))
    if sys.argv[1]=='sheet': import seq,audit; seq.NOW=audit.Now(sys.argv[2],D+'match/suits.mid'); seq.sheet(sys.argv[2],int(sys.argv[3]),sys.argv[4],*[int(v) for v in sys.argv[5:]])
