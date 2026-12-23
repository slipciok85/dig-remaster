from proto import *
LAB=dict(low='Q p b q q h Q h f Q p x Q x x x x x f b q q q p x x f q x h q b x h f x Q x x b f f q q Q Q f q q p x p q b f q b f q p q x h f p h x h x Q q x q f Q f x q x x',
 brink='b q x p h f p h h p q x q Q x q q f Q f p x q f x p x q Q P x x x x x x Q p q Q P x x x q b x p P Q q Q Q q x q f x f Q Q p x q q f h q x Q q Q x x q P x x q Q',
 mag='q x f p x f x f x q Q q Q b p x x x x x Q q p f h q f x P p P p f p p Q x q Q q f Q f p h q Q b q f Q h x b f f x q f q P p q f q q Q p Q f q x f h f f p p h f')
NAME=dict(p='prof',q='3q',f='front',b='back',h='back3',P='profdown',Q='3qdown')
TALL=dict(low=10.4,brink=12.0,mag=12.2,old=12.0)      # rows from the hair to the end of the neck
import match
match.TALL=TALL
def direction(who,p):
    h,s,e=WHO[who]; m=clean(who,p); ha=isin(p,h|e)&m; sk=isin(p,s)&m; a=np.where(ha[5:10])[1]; b=np.where(sk[4:11])[1]
    if len(a)==0 or len(b)==0: a=np.where(ha[2:10])[1]
    return -1 if len(a)==0 or len(b)==0 or b.mean()<a.mean() else 1
def boxof(who,p):
    m=clean(who,p); a=m[2:10]; cols=np.where(a.sum(0)>=2)[0]; return (cols[0],cols[-1]+1) if len(cols)>3 else None
if __name__=='__main__':
    U,_=pickle.load(open('r.pkl','rb')); pr=pickle.load(open('proto.pkl','rb')); po=pickle.load(open('proto_old.pkl','rb')); R={}; WD={}
    from collections import Counter
    cnt=Counter()
    for who in PEOPLE:
        if who=='old':
            for k in U:
                if k[0]!='old': continue
                q=pose(who,patch(*U[k][0]))
                if q: R[k]=(place(who,q[0],q[1],q[2]),0,'o')
            continue
        K,F,ch=pr[who]; lab=LAB[who].split(); assert len(lab)==80,(who,len(lab)); PF=F[ch] if who=='mag' else po[who][1][po[who][2]]
        for k,f in zip(K,F):
            d=np.minimum(dist(PF,f),dist(PF,flip(f))); i=int(d.argmin()); v=lab[i]
            if v=='x' or d[i]>34: cnt[who,'x']+=len(U[k]); continue
            p=patch(*U[k][0]); b=boxof(who,p)
            if not b: continue
            WD.setdefault((who,v,U[k][0][0]),[]).extend([b[1]-b[0]]*len(U[k])); r,c=RC[NAME[v]]; mir=0 if v in 'fb' else int(direction(who,p)<0)
            R[k]=((r,c,mir,(b[0]+b[1])/2,1.8),d[i],v); cnt[who,v]+=len(U[k])
    allw={}
    for (w,v,c),l in WD.items(): allw.setdefault((w,v),[]).extend(l)
    SCALE={}
    for (w,v,c),l in WD.items():
        q=np.median(l)/np.median(allw[w,v]); SCALE[w,v,c]=q
    tot={}
    for (w,v,c),l in WD.items(): tot.setdefault((w,c),[]).extend([SCALE[w,v,c]]*len(l))
    small={k:round(float(np.median(v)),2) for k,v in tot.items() if np.median(v)<.9}; print('small',small); pickle.dump(small,open('small.pkl','wb'))
    print(cnt); pickle.dump((U,R),open('p.pkl','wb')); 
    for w in PEOPLE: show(U,R,w)
