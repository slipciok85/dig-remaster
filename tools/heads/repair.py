# Last look at the places of the heads, before they are written:
#  1. one figure has one head: of two that lie over one another the better one stays
#  2. a chin that reached lower than the new one leaves a scrap of skin in the air: it goes with the old head
#  3. where the old head was taken away and the new one does not reach, the old skin comes back, so that no hole is left
import numpy as np, cv2
from collections import defaultdict, Counter
def fix(EN,IL,g,WHO,SUIT,BH,BW,isin,bent=None,IM=None):
    if bent is None:
        import pickle; bent=pickle.load(open('bent.pkl','rb'))
    stat=Counter(); by=defaultdict(list)
    # --- What only the finished pictures show (frames.py) ---
    # An arm, or a lock of hair beside it, was taken for a head.
    WRONG={(172,m) for m in (5,6,7,11,15,18,20,21,22,23,24,25,46,48,51,52)}
    EN[:]=[e for e in EN if (e[0],e[1]) not in WRONG and not (e[0]==172 and e[1]==62 and e[3]>6)]
    # Digging and in the scene with all three Brink wears the skin of the hero: it was left in place.
    WRONG|={(34,3),(34,4),(53,'58')} # lying on the side
    EN[:]=[e for e in EN if (e[0],e[1]) not in WRONG and not (e[0]==53 and e[4]==58)] # hands behind his head
    AGAIN={(58,47):531,(34,16):64,(34,18):64,(34,24):7} # not from behind
    for n,e in enumerate(EN):
        if (e[0],e[1]) in AGAIN:
            c0,m0,x,y,i,er=e; i=AGAIN[c0,m0]; er=np.asarray(er).astype(bool); lo=np.asarray(IL[i][1]).reshape(BH,BW); A,B_=np.where(er.any(0))[0],np.where(((lo>0)&(lo<255)).any(0))[0]
            dx=int(round((A.min()+A.max()-B_.min()-B_.max())/2)); EN[n]=(c0,m0,x+dx,y,i,np.roll(er,-dx,1))
    skins=list(range(192,198))+list(range(204,213)); REF44=next((q for q in EN if (q[0],q[1])==(44,15)),None); LEFT={e[4] for e in EN if (e[0],e[1])==(44,1)}
    for n,e in enumerate(EN):
        c0,m0,x,y,i,er=e
        if c0 not in (33,44) or IL[i][3]!='brink': continue
        a=g(c0,m0); H,W=a.shape; er=np.asarray(er).astype(bool); P=np.zeros((BH,BW),np.uint8)
        for j in range(BH):
            for k in range(BW):
                if 0<=y+j<H and 0<=x+k<W: P[j,k]=a[y+j,x+k]
        lo=np.asarray(IL[i][1]).reshape(BH,BW); chin=np.where(((lo>0)&(lo<255)).any(1))[0].max()+1; cols=np.where(er.any(0))[0]
        may=np.isin(P,skins); may[chin+1:]=False; may[:,:max(0,cols.min()-1)]=False; may[:,cols.max()+2:]=False
        grown=er.copy()
        for _ in range(14): grown|=may&(cv2.dilate(grown.astype(np.uint8),np.ones((3,3),np.uint8))>0)
        if c0==44 and np.asarray(IL[i][0])[...,3].any() and i in LEFT: # he looks to the right in all of them
            i=next(q[4] for q in EN if (q[0],q[1])==(44,15)); cols=np.where(isin(P,WHO['brink'][0]).any(0))[0]
            ref=REF44; rc=np.where(np.asarray(ref[5]).any(0))[0]; dx=int(cols.min()-rc.min())
            grown=np.roll(grown,-dx,1); x+=dx
        EN[n]=(c0,m0,x,y,i,grown); stat['old face']+=1
    # He looks the other way: told by the grey temple and the shaded jaw of the old head (temple.py).
    import pickle; KEY={v:k for k,v in pickle.load(open('im_keys.pkl','rb')).items() if k[0]!='suit'}
    for n,e in enumerate(EN):
        c0,m0,x,y,i,er=e
        if not ((c0 in (164,262) and i in (2,11)) or (c0==69 and i==424) or (c0,m0,i) in ((34,7,7),(34,85,2),(34,95,2),(312,35,514),(33,18,142),(33,21,11),(172,28,361),(172,56,365)) or (c0==178 and i==11)): continue
        er=np.asarray(er).astype(bool); a=g(c0,m0); H,W=a.shape
        if c0==178:
            t=[k for j in range(BH) for k in range(BW) if er[j,k] and a[y+j,x+k] in (204,205)]
            if not t or np.mean(t)>8: continue
        cols=np.where(er[2:10].sum(0)>=2)[0]; b=(cols[0]+cols[-1]+1)/2; who,rr,c,mir,cx,sm=KEY[i]
        best=min((abs(b-k[4]-round(b-k[4]))+.1*abs(b-k[4])+(5 if k[2]!=c else 0),v,k[4]) for v,k in KEY.items() if k[0]==who and k[1]==rr and k[3]!=mir and k[5]==sm)
        dx=int(round(b-best[2])); i=best[1]; EN[n]=(c0,m0,x+dx,y,i,np.roll(er,-dx,1)); stat['turned']+=1
    # Maggie in the scene with all three: her hair has the colours of a shirt there.
    import extra33
    more=extra33.find(EN,IL,g,isin,BH,BW); EN+=more; stat['maggie']+=len(more)
    for n,e in enumerate(EN):
        if e[0] not in SUIT: by[(e[0],e[1])].append(n)
    drop=set(); AL={}
    def alpha(i):
        if i not in AL: AL[i]=cv2.resize(IL[i][0][...,3].astype(np.float32),(BW,BH),interpolation=cv2.INTER_AREA)
        return AL[i]
    def person(e): w=IL[e[4]][3]; return w if isinstance(w,str) else w[0]
    def grade(e): # how much of a real face or head of hair it takes away
        c0,m0,x,y,i,er=e; a=g(c0,m0); H,W=a.shape; hair,skin,ex=WHO[person(e)]; n=0
        for j,k in zip(*np.where(er)):
            v=a[y+j,x+k]; n+=2*(v in hair)+(v in skin|ex)
        return n
    doubles=[]
    for k,v in by.items():
        for p in v:
            for q in v:
                if p<q and p not in drop and q not in drop and abs(EN[p][2]-EN[q][2])<11 and abs(EN[p][3]-EN[q][3])<13 and person(EN[p])==person(EN[q]):
                    drop.add(p if grade(EN[p])<grade(EN[q]) else q); stat['double']+=1; doubles.append(k)
    def drop_of(e):
        c0,m0,x,y,i,er=e; er=np.asarray(er).astype(bool)
        if c0 in SUIT or er.sum()==0: return None
        a=g(c0,m0); H,W=a.shape; al=alpha(i); R=np.zeros((BH,BW),bool)
        for j in range(BH):
            for k in range(BW):
                if 0<=y+j<H and 0<=x+k<W: R[j,k]=a[y+j,x+k]>0
        R&=~er; last=np.where(er.any(1))[0].max(); near=[]
        for k in range(BW):
            q=np.where(al[:,k]>130)[0]
            if not len(q) or q.max()<last-5 or q.max()>=BH-1: continue
            w=np.where(R[q.max()+1:min(BH,q.max()+7),k])[0]
            if len(w) and w[0]<=5: near.append(int(w[0]))
        if len(near)<3: return None
        return min(int(np.percentile(near,30)),int(np.where(er.any(1))[0].min()),2) if y+2+BH<=H+8 else 0
    # Upright heads of one costume all move or none does, or they would nod with every step.
    votes=defaultdict(list); need={}
    for n,e in enumerate(EN):
        if n in drop: continue
        need[n]=drop_of(e)
        if need[n] is not None and e[4] not in bent: votes[(e[0],e[4])].append(need[n])
    say={k:(int(np.median(v)) if np.mean([q>0 for q in v])>.6 else 0) for k,v in votes.items()}
    out=[]; changed=[]; moved=[]
    for n,e in enumerate(EN):
        if n in drop: continue
        c0,m0,x,y,i,er=e; er=np.asarray(er).astype(bool)
        if c0 in SUIT or er.sum()==0: out.append(e); continue
        a=g(c0,m0); H,W=a.shape; w=person(e); hair,skin,ex=WHO[w]; lo=np.asarray(IL[i][1]).reshape(BH,BW); al=alpha(i)
        B=np.zeros((BH+1,BW+2),np.uint8)
        for j in range(BH+1):
            for k in range(BW+2):
                if 0<=y+j<H and 0<=x+k-1<W: B[j,k]=a[y+j,x+k-1]
        E=np.zeros_like(B,bool); E[:BH,1:-1]=er; er2=er.copy(); last=np.where(er.any(1))[0].max()
        flesh=isin(B,skin|hair|ex)|isin(B,{201,216,224,210,193,194})
        nk=np.where((lo==255).any(0))[0]; lowest=H-1-y
        # A bent head hangs lower than the new one: between its neck and the collar there would be air. Let it down.
        dy=(need[n] or 0) if i in bent else min(say.get((c0,i),0),int(np.where(er.any(1))[0].min()))
        if dy>0:
            y+=dy; er=np.vstack([er[dy:],np.zeros((dy,BW),bool)]); er2=er.copy(); last=np.where(er.any(1))[0].max(); stat['lowered']+=1
            B=np.zeros((BH+1,BW+2),np.uint8)
            for j in range(BH+1):
                for k in range(BW+2):
                    if 0<=y+j<H and 0<=x+k-1<W: B[j,k]=a[y+j,x+k-1]
            flesh=isin(B,skin|hair|ex)|isin(B,{201,216,224,210,193,194}); lowest=H-1-y
            moved.append((c0,m0,e,(c0,m0,x,y,i,er2)))
        # scraps, from below upwards
        for r in range(min(BH-1,last+3),last-1,-1):
            if r+1>lowest: continue
            for k in range(BW):
                if er2[r,k] or not B[r,k+1] or not flesh[r,k+1] or al[r,k]>150: continue
                rest=(B>0); rest[:BH,1:-1]&=~er2
                if rest[r+1,k:k+3].any(): continue                      # stands on something
                if len(nk) and nk.min()-1<=k<=nk.max()+1: continue       # belongs to the neck
                if not len(nk) and not rest[r+1].any(): continue
                # no hand or arm: only a few of them hang together
                n_,l_,s_,_c=cv2.connectedComponentsWithStats((rest[r-1:r+2]&flesh[r-1:r+2]).astype(np.uint8),connectivity=4)
                run=0; q=k
                while q>=0 and rest[r,q+1] and not rest[r+1,q:q+3].any(): run+=1; q-=1
                q=k+1
                while q<BW and rest[r,q+1] and not rest[r+1,q:q+3].any(): run+=1; q+=1
                edge=(k==0 and B[r,0]) or (k==BW-1 and B[r,-1])
                if run>5 or edge: continue
                er2[r,k]=True; stat['scrap']+=1
        # Clothes that went with the old head come back, where the new one does not lie over them.
        W_=B[:BH,1:-1]; own=set(range(192,198))|{201,204,205}|({'low':set(),'brink':set(range(206,213))|{216,219,220,221,222},'old':set(range(206,213))|{219,220,221,222},'mag':set(range(224,236))|{202,203}}[w])
        cloth=(W_>0)&~np.isin(W_,list(own))&er2&(al<95)
        if c0!=33 and cloth.sum()>=2:
            dark=(W_==201)&er2&(al<95); grown=cloth.copy()
            for _ in range(3): grown|=dark&(cv2.dilate(grown.astype(np.uint8),np.ones((3,3),np.uint8))>0)
            er2&=~grown; stat['clothes']+=int(grown.sum())
        # holes: seen through, with the new head above, the body below, and one of them on both sides
        rest=(B[:BH,1:-1]>0)&~er2; skinny=isin(B[:BH,1:-1],skin|ex|{194,193,201}); full=rest|(al>105)
        for r in range(max(1,last-4),min(BH-1,last+1)):
            for k in range(1,BW-1):
                if er[r,k] and er2[r,k] and al[r,k]<70 and skinny[r,k] and rest[r+1:r+4,k].any() and all((al[max(0,r-3):r,k+q]>110).any() for q in (-1,0,1)) and full[r,max(0,k-4):k].any() and full[r,k+1:k+5].any(): er2[r,k]=False; stat['hole']+=1
        if (er2!=er).any(): changed.append((c0,m0,er,er2,i,x,y))
        out.append((c0,m0,x,y,i,er2))
    fix.moved=moved
    return out,stat,doubles,changed
