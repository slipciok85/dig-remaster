"""the scenes of seq.py -> poses of suits.dat with a drawing for everybody in them, and what takes.dat has to know about it
python3 poses.py suits.dat out dump scene ... -> also match/seq/table.pkl: number of the painting -> what it shows"""
import sys,os,pickle,struct,zlib,collections; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2
import ridge,seq,actmap,edits
from addpose import key,glance
from acttakes import MAPS,SHORT,D_
from acttable import beside,SIGHT,RIM,WIDE,DOES,P_
from acts import load
from seq import CLS,WHO,people
STILL=pickle.load(open(D_+'match/still.pkl','rb')); BACK={v:k for k,v in SHORT.items()}
RIMS={} # scene -> function of a column (pixels of the game, from the spot of the actor): the line down to which people are seen who are behind something there
def stand(p,s,kind):
    "the painting that stands for: he stands, or walks, and is seen from that side"
    L=[(v[0]!=kind,v[5],a) for (q,a),v in STILL.items() if q==p and v[1]==s and a not in actmap.ABOVE]; return min(L)[2]
def near(p,clip,n):
    "a painting that shows about the same as this drawing: it is seen if there are no drawings"
    best=None
    for a,L in MAPS[p].items():
        for c,k,f in L:
            if '%s_%s'%(SHORT[p],c)==clip and (best is None or abs(k-n)<best[0]): best=(abs(k-n),a,'m' in f)
    if best is None: return stand(p,1,'idle'),False
    return best[1],best[2]
def evidence(px,on,x,y,L,c):
    "where two of the drawings meet, whose colours are seen there: (one, other) -> how many more pixels of the one"
    h,w=on.shape; own=people(px,on,c); M={}; K=2; r={}
    for p,q,each in L:
        f=np.zeros((h*K,w*K,3),np.float32); seq.put(f,p,q,each,x,y,K); g=np.full_like(f,255.); seq.put(g,p,q,each,x,y,K); M[p]=cv2.resize((np.abs(f-g).max(2)<60).astype(np.float32),(w,h),interpolation=cv2.INTER_AREA)>.5
    for a in M:
        for b in M:
            if a<b: both=M[a]&M[b]; r[a,b]=int((both&own.get(a,both&False)).sum())-int((both&own.get(b,both&False)).sum())
    return r
def ranks(c,Q,keys,G,S):
    "picture -> the people in it from the back to the front. Nobody comes before somebody else for the blink of an eye: the pictures beside this one count as well"
    E=[evidence(S[k][2],S[k][3],S[k][0],S[k][1],[(p,Q[k][p],G[k][p][2]) for p in Q[k]],c) if len(Q[k])>1 else {} for k in keys]; R={}
    for i,k in enumerate(keys):
        def over(a,b):
            f=1 if a<b else -1; q=(min(a,b),max(a,b)); return f*sum(E[j].get(q,0)/(1+abs(j-i)) for j in range(max(0,i-3),min(len(keys),i+4)))
        r=[]
        for p in sorted(Q[k],key=['maggie','brink','low'].index): # each one is put below those that lie over him
            n=len(r)
            while n>0 and over(r[n-1],p)>0: n-=1
            r.insert(n,p)
        f=[p for p in r if i in edits.FRONT.get((c,p),())]; R[k]=[p for p in r if p not in f]+f
    return R
class Table:
    def __init__(s,first,A): s.first=first; s.A=A; s.have={}; s.L=[]
    def alias(s,p,clip,n,m,rim,base,f,above=-1.,spin=0,quick=False):
        k=(p,clip,n,bool(m),rim,round(above),spin,quick)
        if k in s.have: return s.have[k]
        a=s.first+len(s.L); w,h=s.A[base][:2]; at=(w/2,h*.97); kind=clip.split('_')[0]
        if kind!='act': e=beside(p,SIGHT.index(clip.split('_')[1])); at=(at[0]+(-e[0] if m else e[0]),at[1]+e[1])
        s.have[k]=a; s.L.append(dict(art=a,person=p,does=dict(idle=1,walk=2,run=2,act=3)[kind],quick=kind=='run' or quick,sight=None if kind=='act' else SIGHT.index(clip.split('_')[1]),clip=clip[4:] if kind=='act' else None,number=n,mirrored=bool(m),base=base,flip=bool(m)!=bool(f),w=w,h=h,at=at,above=float(above),spin=float(-spin if m else spin),rim=None if rim is None else np.array(rim,np.float32)/8)); return a
    def paint(s,k,q):
        "a painting that is new, RGBA"
        if k not in s.have: s.have[k]=s.first+len(s.L); s.L.append(dict(art=s.have[k],paint=q,w=q.shape[1],h=q.shape[0]))
        return s.have[k]
def scene(c,R,T,dump_people=None):
    "-> [(key of the picture, parts, what is no person)]"
    Q,keys,G=seq.chosen(c,R); S=dict(seq.scene(R,c)); O=[]; cutline(c,Q,keys,G,S)
    first=ranks(c,Q,keys,G,S)
    for k in keys:
        x,y,px,on=S[k]; own={p:m for p,m in people(px,on,c).items() if (c,p) not in edits.NOBODY}; L=[(p,Q[k][p],G[k][p][2]) for p in first[k]]; parts=[]
        for p,q,each in L:
            if q[7]=='old': parts.append(q[8]); continue
            d,clip,n,m,gx,gy,hid,how=q[:8]; behind=q[8] if len(q)>8 else None; kind=clip.split('_')[0]; scale=8/each
            base,f=near(p,clip[4:],n) if kind=='act' else (stand(p,SIGHT.index(clip.split('_')[1]),kind),False)
            while T.A[base][2]&16: base=struct.unpack_from('<II',T.A[base][3],0)[0]
            w,h=T.A[base][:2]; X=gx-w/2/each; Y=gy-h*.97/each; line=None
            if behind is not None: at=(np.arange(w//RIM+2+2*WIDE)-WIDE)*RIM; line=tuple(int(np.clip(round((behind(X+u/each)-Y)*each*8),-32000,32000)) for u in at)
            above=(-2. if how[1]<-1.5 else max(0.,(how[1]-Y)*each)) if isinstance(how,tuple) else max(0.,(y+np.nonzero(own[p].any(1))[0].min()-Y)*each) if how=='above' and p in own else -1.
            parts.append((T.alias(p,clip,0 if kind!='act' else n,m,line,base,f,above,seq.SPIN.get(tuple(q[:6]),0),(c,p) in edits.QUICK),X,Y,scale,0,0))
        i_=keys.index(k)
        for a_ in edits.ALSO.get((c,i_),()): parts.append((a_[0] if isinstance(a_[0],int) else T.paint(a_[0],edits.PAINT[a_[0][0]](T.A,*a_[0][1:])),a_[1],a_[2],a_[3],0,0))
        for p,q,each in L: # and what the glass shows of him, last: the engine knows it by that
            g=edits.GLASS.get((c,p),({},None,{})); at_=g[0].get(i_)
            if at_ is None or q[7]=='old': continue
            clip,n,m=q[1],q[2],not q[3]; kind=clip.split('_')[0]; scale=8/each; base,f=near(p,clip[4:],n) if kind=='act' else (stand(p,SIGHT.index(clip.split('_')[1]),kind),False)
            while T.A[base][2]&16: base=struct.unpack_from('<II',T.A[base][3],0)[0]
            w,h=T.A[base][:2]; X=at_[0]-w/2/each; Y=at_[1]-h*.97/each; at=(np.arange(w//RIM+2+2*WIDE)-WIDE)*RIM; b_=g[2].get(i_); sill=lambda u:g[1](u) if b_ is None else min(g[1](u),155-5.7*(u-b_)); line=tuple(int(np.clip(round((sill(X+u/each)-Y)*each*8),-32000,32000)) for u in at); parts.append((T.alias(p,clip,0 if kind!='act' else n,m,line,base,f,-1.,0),X,Y,scale,0,0))
        rest=on.copy(); v=np.where(on,px,0)
        gone=[p for p in own if p in Q[k] or edits.FIX.get((c,p),{}).get(keys.index(k),0) is None] # whoever is not drawn stays in the picture as he is
        for p in gone: rest&=~own[p]
        if any(p not in own for p in Q[k]) and c not in (102,106,124,213,214): # he was put there by hand, and nothing tells which pixels were his: all that has their colours
            rest&=~((v>=192)&(v<240)); rest&=~(seq.near_dark(v,on,c)&rest)
        if len(gone)==len(own):
            for p,a,b in WHO:
                if p in own: rest&=~((v>=a)&(v<b))
        if c in edits.BARE: rest[:]=False
        if (c,i_) in edits.KEEP: rest|=on&~((v>=192)&(v<240))&edits.KEEP[c,i_](seq.colours(c)[v].astype(int),np.arange(rest.shape[1])[None]+x,np.arange(rest.shape[0])[:,None]+y)
        if (c,i_) in edits.GONE: g_=edits.GONE[c,i_]; rest&=~(g_(seq.colours(c)[v].astype(int),np.arange(rest.shape[1])[None]+x,np.arange(rest.shape[0])[:,None]+y) if g_ else rest) # what he holds in his hands was drawn with him
        if c==229: # the apparition has the colours that people have elsewhere: all that is not one of the two men belongs to it
            X_=np.arange(rest.shape[1])[None]+x; Y_=np.arange(rest.shape[0])[:,None]+y; two=(X_>=90)&(X_<146)&(Y_>55)&(Y_<137); rest=on&~(two&np.any([own[p] for p in ('low','brink') if p in own]+[np.zeros(on.shape,bool)],0))
            n_,l_,s_,_=cv2.connectedComponentsWithStats(rest.astype(np.uint8),connectivity=8)
            for j_ in range(1,n_):
                if s_[j_,4]<8 and two[l_==j_].any(): rest&=l_!=j_
        if c in (213,214): # whoever is seen in the glass is drawn anew, and so are the rings on it, see RemasterRings
            rest&=np.arange(rest.shape[1])[None]+x>=136
        if parts or c in (213,214) or (c in (71,102,106,117,230) and rest.any()): O.append((k,parts,rest)) # light and smoke without anybody stay a matter of the game's own picture. The creature must not change when the last one has gone
    return O
def cutline(c,Q,keys,G,S):
    "adds to each drawing that is hidden below: the line as a function of the column"
    H={}; E={}
    for i,k in enumerate(keys):
        x,y,px,on=S[k]; own=people(px,on,c)
        for p in Q[k]:
            if i in edits.HOLE.get((c,p),()) and p in own:
                m=max(seq.parts_of(cv2.dilate(own[p].astype(np.uint8),np.ones((2,2),np.uint8))),key=lambda q:q.sum())&own[p]; xs=np.nonzero(m.any(0))[0]; low=np.array([np.nonzero(m[:,u])[0].max()+1 if m[:,u].any() else -1 for u in range(xs.min(),xs.max()+1)],float); I=np.nonzero(low>0)[0]; low=np.interp(np.arange(len(low)),I,low[I]); low=np.array([low[max(0,j-2):j+3].max() for j in range(len(low))]); x0,x1=x+xs.min(),x+xs.max()+1
                E[k,p]=(lambda u,low=low,x0=x0,x1=x1,y=y:4000. if u<x0 else -4000. if u>x1 else y+float(np.interp(u-x0,np.arange(len(low)),low)))
            if (c,p) in edits.EDGE and i in edits.EDGE[c,p][0]:
                _,l,r=edits.EDGE[c,p]; l=x+np.nonzero(own[p].any(0))[0].min() if l is None else l; E[k,p]=(lambda u,l=l,r=r:4000. if l<=u<=r else -4000.)
    for k in keys:
        x,y,px,on=S[k]; own=people(px,on,c)
        for p in Q[k]:
            q=Q[k][p]
            if q[7]=='below' and p in own: H[k,p]=(x,y,own[p])
    for k,p in E: Q[k][p]=tuple(Q[k][p][:8])+(E[k,p],); H.pop((k,p),None)
    if not H: return
    line=RIMS.get(c)
    if line is None: # the lowest place where any of them is seen there, column by column
        x0=min(v[0] for v in H.values()); x1=max(v[0]+v[2].shape[1] for v in H.values()); low=np.full(x1-x0,-999.)
        for x,y,m in H.values():
            for u in np.nonzero(m.any(0))[0]: v=np.nonzero(m[:,u])[0].max(); low[x+u-x0]=max(low[x+u-x0],y+v+1)
        i=np.nonzero(low>-999)[0]; full=np.interp(np.arange(len(low)),i,low[i]); full=np.convolve(np.pad(full,3,mode='edge'),np.ones(7)/7,'valid'); line=lambda u:float(np.interp(u-x0,np.arange(len(full)),full))
    for k,p in H: Q[k][p]=tuple(Q[k][p][:8])+(line,)
_whole={}
def even(m,a,parts):
    "the same size in all pictures of a scene; he stays where he stands"
    co=struct.unpack_from('<i',m,a)[0]; L=[list(struct.unpack_from('<i3f2i',m,a+28+24*j)) for j in range(parts)]; each=edits.EVEN[co]
    if not _whole:
        from acttable import parts as table_
        _whole.update({t['art']:t for t in table_()[0]})
    for q in L:
        t=_whole.get(q[0])
        if t is None or t['does'] not in (1,2,3): return None # what is cut off somewhere stays as large as it is
        X,Y=t['moments'][0][3:5] if t['does']==3 else t['at']; X=t['w']-X if q[4] else X; q[1]+=(q[3]-each)/8*X; q[2]+=(q[3]-each)/8*Y; q[3]=each
    return L
def write(src,dst,T,N):
    "N: scene -> what scene() gives, with the pictures"
    b=open(src,'rb').read(); o=4+768+256; n,=struct.unpack_from('<I',b,o); o+=4; A0=o
    for _ in range(n): w,h,s,z=struct.unpack_from('<4I',b,o); o+=16+z
    arts=b[A0:o]; c0,whole,pk=struct.unpack_from('<3I',b,o); m=zlib.decompress(b[o+12:o+12+pk]); tail=b[o+12+pk:]; more=[]
    for t in T.L:
        if 'paint' in t: q=t['paint'].transpose(2,0,1); z=zlib.compress(np.diff(q,axis=2,prepend=0).astype(np.uint8).tobytes(),9); more.append(struct.pack('<4I',t['w'],t['h'],1,len(z))+z); continue
        w,h=t['w'],t['h']; s=T.A[t['base']][2]&15; last=np.full(w,2047*16,np.int32)
        if t['rim'] is not None: last=np.clip(np.interp(np.arange(w),(np.arange(len(t['rim']))-WIDE)*RIM,t['rim'])*16,0,2047*16)
        z=struct.pack('<II',t['base'],int(t['flip']))+np.asarray(last).round().astype('<i2').tobytes(); more.append(struct.pack('<4I',w,h,s|16,len(z))+z)
    d=0; old=[]; mine={(c,q[0]) for c in N for q in N[c][0]}; dropped=0
    for _ in range(c0):
        a=d; co,w,h,x,y,k,parts=struct.unpack_from('<6iI',m,d); d+=28+24*parts; ke,=struct.unpack_from('<I',m,d); d+=4+80; r=m[d]; d+=1
        if r: d+=(w*h+7)//8
        if (co,ke) in mine or (co in N and (k&255)==9 and ke not in N[co][1]): dropped+=1; continue
        L=edits.INSTEAD.get((co,ke)) or (even(m,a,parts) if co in edits.EVEN else None)
        old.append(m[a:d] if not L else struct.pack('<6iI',co,w,h,x,y,k,len(L))+b''.join(struct.pack('<i3f2i',*q) for q in L)+m[a+28+24*parts:d])
    new=[]
    for c,(O,S) in N.items():
        for ke,parts,rest in O:
            x,y,px,on=S[ke]; h,w=on.shape; q=np.where(on,CLS[px],0).astype(np.uint8); assert key(q,c,w,h,x,y)==ke
            new.append(struct.pack('<6iI',c,w,h,x,y,2,len(parts))+b''.join(struct.pack('<i3f2i',*p) for p in parts)+struct.pack('<I',ke)+glance(q)+(b'\1'+np.packbits(rest.astype(np.uint8).ravel(),bitorder='little').tobytes() if rest.any() else b'\0'))
    m=b''.join(old)+b''.join(new); z=zlib.compress(m,9); open(dst+'.part','wb').write(b[:4+768+256]+struct.pack('<I',n+len(T.L))+arts+b''.join(more)+struct.pack('<3I',len(old)+len(new),len(m),len(z))+z+tail); os.replace(dst+'.part',dst); print(n,'+',len(T.L),'paintings;',c0,'-',dropped,'+',len(new),'poses')
def suits(c,R,T):
    "Low in his flying chair, see edits.SUITS: he is alone there, and nobody has to look for him in the pictures"
    S=dict(seq.scene(R,c)); K=seq.played(c); O=[]
    for i,(clip,n,m,x,y,size) in sorted(edits.SUITS[c].items()):
        if K[i] not in S: continue
        base,f={'slant48':(9,False),'behind48':(2,False),'slant49':(1 if n<16 else 8 if n<26 else 9 if n<36 else 2,False),'slant52':(9,False)}[clip.split('_')[2].split('.')[0]]
        while T.A[base][2]&16: base=struct.unpack_from('<II',T.A[base][3],0)[0]
        w,h=T.A[base][:2]; O.append((K[i],[(T.alias('low',clip,n,m,None,base,f),x-w/2*size/8,y-h*.97*size/8,size,0,0)],np.zeros(S[K[i]][3].shape,bool)))
    return O
def main(src,dst,dump,scenes):
    import audit; seq.NOW=audit.Now(dump,src); R=ridge.pictures(dump); A,_=load(src); A=A[:struct.unpack_from('<I',open(src,'rb').read(4+768+256+4),4+768+256)[0]]; T=Table(len(A),A); N={}
    for c in scenes: S=dict(seq.scene(R,c)); N[c]=((suits if c in edits.SUITS else scene)(c,R,T),S); print(c,len(N[c][0]),'pictures,',len(T.L),'drawings so far',flush=True)
    write(src,dst,T,N); pickle.dump([t for t in T.L if 'paint' not in t],open(D_+'match/seq/table.pkl','wb'))
if __name__=='__main__': main(sys.argv[1],sys.argv[2],sys.argv[3],[int(c) for c in sys.argv[4:]])
