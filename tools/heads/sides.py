import sys; sys.argv=['x','1','none']
src=open('repairview.py').read(); i=src.index("def comp("); j=src.index("rng=")
from export import *
exec(src[i:j]); IL,EN=pickle.load(open('ex.pkl','rb')); bent=pickle.load(open('bent.pkl','rb')); T=[]; seen=set()
def side(q,hair,skin):
    ha=np.where(np.isin(q[1:9],list(hair)))[1]; sk=np.where(np.isin(q[3:12],list(skin)))[1]
    return 0 if len(ha)<6 or len(sk)<6 else sk.mean()-ha.mean()
for e in EN:
    c0,m0,x,y,i_,er=e
    if c0 in SUIT: continue
    w=IL[i_][3]; w=w if isinstance(w,str) else w[0]; hair,skin,ex=WHO[w]; hair=set(hair)|({201,203} if c0==33 and w=='mag' else set()); sk=set(skin)|({193,194,195,196,197} if w=='brink' else {196,231,234} if w=='mag' else set()); er=np.asarray(er).astype(bool); a=g(c0,m0); P_=np.zeros((BH,BW),np.uint8)
    for q in range(BH):
        for k in range(BW):
            if er[q,k] and 0<=y+q<a.shape[0] and 0<=x+k<a.shape[1]: P_[q,k]=a[y+q,x+k]
    lo=np.asarray(IL[i_][1]).reshape(BH,BW); lo=np.where(lo==255,0,lo); A,B_=side(P_,hair,sk),side(lo,WHO[w][0],set(skin))
    if A*B_<0 and abs(A)>1.3 and abs(B_)>.8: T.append((abs(A),e))
from collections import Counter; print(len(T),Counter(t[1][0] for t in T).most_common())
S=Image.new('RGB',(12*220,7*140),(20,20,20)); D=ImageDraw.Draw(S); n=0
for q,e in sorted(T,key=lambda t:(t[1][0],t[1][1])):
    k=(e[0],e[4],np.asarray(e[5]).tobytes())
    if k in seen or n>=84: continue
    seen.add(k); o,b=comp(e[0],e[1],e[2],e[3],e[4],np.asarray(e[5]).astype(bool)); S.paste(Image.fromarray(np.hstack([o,b]).clip(0,255).astype(np.uint8)),(n%12*220,n//12*140+12)); D.text((n%12*220,n//12*140),f'{e[0]}/{e[1]} p{e[4]} {q:.1f}',fill='white'); n+=1
S.save('/tmp/sp/sides.png'); print(n)
