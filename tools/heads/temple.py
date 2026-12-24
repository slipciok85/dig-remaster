import sys; sys.argv=['x','1','none']
src=open('repairview.py').read(); i=src.index("def comp("); j=src.index("rng=")
from export import *
exec(src[i:j]); IL,EN=pickle.load(open('ex.pkl','rb')); K={v:k for k,v in pickle.load(open('im_keys.pkl','rb')).items() if k[0]!='suit'}
from collections import Counter
def full(e):
    c0,m0,x,y,p,er=e; a=g(c0,m0); P_=np.zeros((BH,BW),np.uint8)
    for q in range(BH):
        for k in range(BW):
            if 0<=y+q<a.shape[0] and 0<=x+k<a.shape[1]: P_[q,k]=a[y+q,x+k]
    return P_
bad=[]; n=Counter()
for e in EN:
    if e[0] in SUIT or e[4] not in K: continue
    who,r,c,mir,cx,sm=K[e[4]]; er=np.asarray(e[5]).astype(bool); P_=full(e); lo=np.asarray(IL[e[4]][1]).reshape(BH,BW); lo=np.where(lo==255,0,lo)
    if who=='low':
        t=np.where(np.isin(P_,[204,205])&er); u=np.where(np.isin(lo,[204,205]))
        if len(t[0])<1 or len(u[0])<2: continue
        h=np.where((P_>0)&er&(np.arange(BH)[:,None]>3)&(np.arange(BH)[:,None]<10))[1]; h2=np.where((lo>0)&(np.arange(BH)[:,None]>3)&(np.arange(BH)[:,None]<10))[1]
        a,b=t[1].mean()-(h.min()+h.max())/2,u[1].mean()-(h2.min()+h2.max())/2
        n['low']+=1
        if a*b<0 and abs(a)>1 and abs(b)>1: bad.append((e,a))
    elif r==3:
        q=[(y,x) for y in range(3,11) for x in range(BW) if er[y,x] and P_[y,x] in ((209,208,201,193,192) if who=='brink' else (201,224)) and y+1<BH and P_[y+1,x] in set(WHO[who][1])-{208,209}|{193,194,196,197} and P_[y-1,x] in set(WHO[who][1])|{222}]
        n[who]+=1
        if len(q)<2: continue
        rows=Counter(y for y,x in q); y=rows.most_common(1)[0][0]; xs=[x for yy,x in q if yy==y]; h=np.where(er[y]&(P_[y]>0))[0]; a=np.mean(xs)-(h.min()+h.max())/2
        want=1 if a>0 else -1; have=-1 if mir else 1
        if abs(a)>=1 and want!=have: bad.append((e,a))
print(n,len(bad),Counter((e[0],e[4]) for e,a in bad).most_common(60))
S=Image.new('RGB',(8*330,7*170),(20,20,20)); D=ImageDraw.Draw(S); m=0; done=set()
for e,a in bad:
    k=(e[0],e[4],np.asarray(e[5]).tobytes())
    if k in done or m>=56: continue
    done.add(k); o,q=comp(e[0],e[1],e[2],e[3],e[4],np.asarray(e[5]).astype(bool)); S.paste(Image.fromarray(np.hstack([o,q]).clip(0,255).astype(np.uint8)).resize((320,150)),(m%8*330,m//8*170+14)); D.text((m%8*330,m//8*170),f'{e[0]}/{e[1]} p{e[4]} {a:.1f}',fill='white'); m+=1
S.save('/tmp/sp/temple.png'); print(m); pickle.dump(bad,open('/tmp/bad.pkl','wb'))
