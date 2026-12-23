from match import *
EYE=dict(low={201,202,192},brink={216,217,218,219},mag={224,225,226,217,218},old={216,217,218})
CHIN=dict(low=10.2,brink=11.4,mag=10.6,old=11.4)     # rows from the hair to the end of the chin
def clean(who,p):
    'the head alone: hair, skin and what lies within, joined to the hair at the anchor'
    h,s,e=WHO[who]; m=isin(p,h|s|e|EYE[who])
    m[12:]=False
    n,l,st,_=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=4); 
    c=l[2:4,4:13]; c=c[c>0]
    if len(c)==0: return m
    k=np.bincount(c).argmax(); return l==k
def pose(who,p):
    h,s,e=WHO[who]; m=clean(who,p); ha=isin(p,h|e)&m; sk=isin(p,s)&m
    R0=2; H=int(round(CHIN[who])); a=m[R0:R0+H-2]; cols=np.where(a.sum(0)>=2)[0]
    if len(cols)<4: return None
    x0,x1=cols[0],cols[-1]+1; w=x1-x0; cen=(x0+x1)/2; face=sk[R0:R0+H-1]; n=face.sum()
    ys,xs=np.where(face); off=((xs+.5).mean()-cen)/w if n else 0
    best=(0,)
    for y in range(R0+2,R0+9):
        r=sk[y]; t=np.where(r)[0]
        if len(t)<2: continue
        lo,hi=t[0],t[-1]; d=isin(p[y],EYE[who]); d&=~(isin(p[y],h) if who=='brink' else np.zeros(BW,bool))
        side=1 if off>0 else -1
        # the outer eye may lie at the very edge of the face
        lo2=lo-(1 if off<-.05 else 0); hi2=hi+(1 if off>.05 else 0)
        if off<-.05: hi2=min(hi2,lo+7)
        if off>.05: lo2=max(lo2,hi-7)
        q=[x for x in range(max(lo2,0),min(hi2,BW-1)+1) if d[x]]
        if not q: continue
        runs=[]
        for x in q:
            if runs and x==runs[-1][1]+1: runs[-1][1]=x
            else: runs.append([x,x])
        runs=[z for z in runs if z[1]-z[0]<=3]
        if not runs: continue
        sc=min(len(runs),2)*2+(1 if R0+3<=y<=R0+5 else 0)
        if sc>best[0]: best=(sc,y,runs)
    info=dict(x0=x0,x1=x1,n=int(n),off=float(off),w=w,eye=best)
    if n<16 and abs(off)<.12 or n<9: return ('back',0,info)
    if best[0]==0:
        if n<26: return ('back3',off<0,info)
        return ('prof',off<0,info)
    y,runs=best[1],best[2]; low=y-R0>=6
    if len(runs)>=2:
        mid=(runs[0][0]+runs[-1][1]+1)/2; rel=(mid-cen)/w
        if abs(rel)<.075 and abs(off)<.1: return ('front',0,info)
        return ('3qdown' if low else '3q',(rel+off)<0,info)
    if n<22: return ('back3',off<0,info)
    return ('profdown' if low else 'prof',off<0,info)
RC=dict(prof=(0,0),front=(2,0),back=(3,0),back3=(3,1),profdown=(3,2)); RC['3q']=(1,0); RC['3qdown']=(3,3)
def place(who,v,mir,info):
    'centre of the box and top of the new head in the window'
    r,c=RC[v]; return (r,c,int(mir),(info['x0']+info['x1'])/2,2-.25)
if __name__=='__main__':
    U,_=pickle.load(open('r.pkl','rb')); R={}
    from collections import Counter
    cnt=Counter()
    for k in U:
        q=pose(k[0],patch(*U[k][0]))
        if q is None: continue
        v,mir,info=q; R[k]=(place(k[0],v,mir,info),list(['prof','3q','front','back','back3','profdown','3qdown']).index(v)); cnt[k[0],v]+=len(U[k])
    print(cnt); pickle.dump((U,R),open('p.pkl','wb'))
    for w in PEOPLE: show(U,R,w)
