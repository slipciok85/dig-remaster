from export import *
IL,EN=pickle.load(open('ex.pkl','rb')); out=[]
for e in EN:
    c0,m0,x,y,i,er=e
    if c0 in SUIT: continue
    a=g(c0,m0); H,W=a.shape; B=np.zeros((BH,BW),np.uint8)
    for j in range(BH):
        for k in range(BW):
            if 0<=y+j<H and 0<=x+k<W: B[j,k]=a[y+j,x+k]
    who=IL[i][3]; w=who if isinstance(who,str) else who[0]; hair=WHO[w][0]; lo=np.asarray(IL[i][1]).reshape(BH,BW)
    rest=isin(B,hair)&~er; rest&=~((lo>0)&(lo<255)) if 0 else rest
    n=int(rest.sum())
    if n>=3: out.append((w,n,e))
import collections
print(len(out),len(EN)); print(collections.Counter((o[0],o[2][0]) for o in out).most_common(40))
pickle.dump(out,open('left.pkl','wb'))
S=Image.new('RGB',(20*92,8*112),(95,95,115)); D=ImageDraw.Draw(S); seen=set(); n=0
for w,k_,(c0,m0,x,y,i,er) in sorted(out,key=lambda o:-o[1]):
    a=g(c0,m0); H,W=a.shape; B=np.zeros((22,22),np.uint8)
    for j in range(22):
        for k in range(22):
            if 0<=y+j-1<H and 0<=x+k-2<W: B[j,k]=a[y+j-1,x+k-2]
    if (w,B[:14].tobytes()) in seen: continue
    seen.add((w,B[:14].tobytes()))
    if n<160:
        im=np.where((B>0)[...,None],P[15][B],[95,95,115]).astype(np.uint8); E_=np.zeros((22,22),bool); E_[1:1+BH,2:2+BW]=er; im[E_]=(im[E_]*.5+np.array([0,255,0])*.5).astype(np.uint8)
        S.paste(Image.fromarray(im).resize((88,96),0),(n%20*92,n//20*112+12)); D.text((n%20*92,n//20*112),f'{c0}/{m0} {k_}',fill='white')
    n+=1
print(n); S.save('/tmp/sp/q.png')
