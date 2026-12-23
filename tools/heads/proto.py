from pose import *
def cmap(who,p):
    h,s,e=WHO[who]; m=clean(who,p); o=np.zeros((BH,BW),np.int8); o[m&isin(p,h|(e if who!='mag' else set()))]=1; sk=isin(p,s)&m; o[sk]=2
    for y in range(3,10):
        t=np.where(sk[y])[0]
        if len(t)>1:
            for x in range(t[0]-1,t[-1]+2):
                if 0<=x<BW and isin(p[y],EYE[who])[x] and m[y,x] and (who!='brink' or not isin(p[y],h)[x]) and p[y,x]!=(193 if who=='low' else 0): 
                    if t[0]<=x<=t[-1]: o[y,x]=3
    return o
def feat(o):
    'aligned on the box of the head: 12 x 13'
    ys,xs=np.where(o[2:12]>0); 
    if len(xs)<20: return None
    x0,x1=np.percentile(xs,4),np.percentile(xs,96); cx=int(round((x0+x1)/2)); q=np.zeros((12,15),np.int8)
    for i in range(15):
        x=cx-7+i
        if 0<=x<BW: q[:,i]=o[2:14,x]
    q[10:]=0; return q
def dist(A,b): # A n,12,15
    d=(A!=b).astype(np.float32); d[(A==3)|(b[None]==3)]*=2.2; return d.sum((1,2))
def flip(q): return q[:,::-1]
if __name__=='__main__':
    U,_=pickle.load(open('r.pkl','rb')); out={}
    for who in PEOPLE[:3]:
        ks=[k for k in U if k[0]==who]; F=[]; K=[]
        for k in sorted(ks,key=lambda k:-len(U[k])):
            f=feat(cmap(who,patch(*U[k][0])))
            if f is not None: F.append(f); K.append(k)
        F=np.array(F); near=np.full(len(F),1e9); W=np.array([len(U[k])**.35 for k in K]); chosen=[]
        for n in range(80):
            i=int(np.argmax(near*W)) if n else 0; chosen.append(i); near=np.minimum(near,np.minimum(dist(F,F[i]),dist(F,flip(F[i]))))
        out[who]=(K,F,chosen); print(who,len(K),near.max(),np.mean(near))
        S=Image.new('RGB',(16*122,5*142),(95,95,115)); D=ImageDraw.Draw(S)
        for j,i in enumerate(chosen):
            p=patch(*U[K[i]][0]); I2=Image.fromarray(np.dstack([P[15][p],np.where(p>0,255,0).astype(np.uint8)])).resize((BW*6,BH*8),0); X,Y=j%16*122,j//16*142; S.paste(I2,(X,Y+14),I2); D.text((X+2,Y),f'{j} ({len(U[K[i]])})',fill='yellow')
        S.save(f'/tmp/sp/pr_{who}.png')
    pickle.dump(out,open('proto.pkl','wb'))
