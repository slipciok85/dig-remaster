import pickle,numpy as np,cv2,sys; from collections import defaultdict
C,I,P=pickle.load(open('/home/claude/work/heads/cels.pkl','rb'))
def g(c,m):
    a=C[(c,m)]
    if I[c][2]==5: return np.where(a==255,0,np.where(a==0,224,a)).astype(np.uint8)
    pl=np.frombuffer(I[c][4],np.uint8); q=pl[np.minimum(a,len(pl)-1)]; return np.where(a>0,np.where(q==0,224,q),0).astype(np.uint8)
WHO=dict(low=({192,193},{194,195,196,197},{204,205}),brink=({221,222},{208,209,210,211,212},set()),mag=({224,225,226},{229,230,231,232,233,234,235},set()),old=({219,220,221,222},{210,211,212},set()))
def isin(a,s): return np.isin(a,list(s))
def heads(c,m):
    a=g(c,m); H,W=a.shape; out=[]
    if H<7 or W<5: return out
    for who,(hair,skin,ex) in WHO.items():
        if who=='old' and c not in (215,216,217,220,223,224,225,213,222): continue
        if who=='brink' and c in (215,223): continue
        h=isin(a,hair).astype(np.uint8); s=isin(a,skin)
        if h.sum()<8 or s.sum()<4: continue
        n,l,st,_=cv2.connectedComponentsWithStats(h,connectivity=8)
        for k in range(1,n):
            x,y,w,hh,ar=st[k]
            if ar<10 or w<5 or w>16 or hh>16: continue
            # skin just below or beside
            y1=min(H,y+11); x0,x1=max(0,x-3),min(W,x+w+3)
            if s[y:y1,x0:x1].sum()<8: continue
            out.append((who,x,y,w,hh))
    return out
if __name__=='__main__':
    U=defaultdict(list); hum=defaultdict(int)
    for (c,m) in C:
        for who,x,y,w,hh in heads(c,m):
            a=g(c,m); p=np.zeros((12,16),np.uint8); X0,Y0=x-3,y-1
            for j in range(12):
                for i in range(16):
                    if 0<=Y0+j<a.shape[0] and 0<=X0+i<a.shape[1]: p[j,i]=a[Y0+j,X0+i]
            hair,skin,ex=WHO[who]; q=np.where(isin(p,hair|skin|ex|{201,216,224}),p,0)
            U[(who,q[:10].tobytes())].append((c,m,x,y)); hum[(who,c)]+=1
    print(len(U)); print(dict(hum))
    from collections import Counter
    print(Counter(k[0] for k in U)); z=sorted(U.items(),key=lambda t:-len(t[1])); print([len(v) for k,v in z][:40], sum(len(v)==1 for v in U.values()))
    pickle.dump(dict(U),open('u.pkl','wb'))
