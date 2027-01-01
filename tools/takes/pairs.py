"""films in which two people hold each other: before plain green above and plain magenta below -> each of them by himself, at the place where he is
python3 pairs.py hole | ledge"""
import sys; sys.path[:0]=['/home/claude/work/drawn']
import key,cv2,numpy as np,os
D='/home/claude/work/drawn/'
def plate(F):
    "the empty picture: every row has one colour"
    n,h,w,_=F.shape; P=np.zeros((h,3),np.float32)
    for y in range(h):
        a=F[::6,y].reshape(-1,3).astype(int); g=a[:,1]-np.maximum(a[:,0],a[:,2]); m=np.minimum(a[:,0],a[:,2])-a[:,1]; k=(g>70)|(m>120); P[y]=np.median(a[k],0) if k.mean()>.05 else np.nan
    bad=np.nonzero(np.isnan(P[:,0]))[0]
    for y in bad: a=F[::6,y].reshape(-1,3); P[y]=np.median(a[np.abs(a.astype(int)-np.median(a,0)).max(1)<30],0)
    return P
def cut(a,P):
    EDGE_=np.nonzero(np.minimum(P[:,0],P[:,2])-P[:,1]>120)[0][0] # specks along the edge of the ground are nothing
    a=a.astype(np.float32); B=np.broadcast_to(P[:,None],a.shape); r,g,b=a[...,0],a[...,1],a[...,2]; kg=(g-np.maximum(r,b))/np.maximum(1,B[...,1]-np.maximum(B[...,0],B[...,2])); km=(np.minimum(r,b)-g)/np.maximum(1,np.minimum(B[...,0],B[...,2])-B[...,1]); isg=B[...,1]-np.maximum(B[...,0],B[...,2])>70; ism=np.minimum(B[...,0],B[...,2])-B[...,1]>120
    k=np.where(isg,kg,np.where(ism,km,0)); al=1-np.clip((k-.04)/.86,0,1); far=np.abs(a-B).max(-1); al=np.where(isg|ism,al,np.clip((far-26)/60,0,1)); al=np.where(far<16,0,al)
    solid=(al>.5).astype(np.uint8); n,l,s,_=cv2.connectedComponentsWithStats(solid,connectivity=8); keep=np.zeros(n,bool); keep[1:]=(s[1:,4]>60)&~((s[1:,3]<12)&(s[1:,4]<700)&np.array([abs(s[k,1]+s[k,3]/2-EDGE_)<16 for k in range(1,n)],bool)); al=np.where(cv2.dilate(keep[l].astype(np.uint8),np.ones((5,5),np.uint8))>0,al,0); n,l,s,_=cv2.connectedComponentsWithStats((al<.5).astype(np.uint8),connectivity=4); hole=np.zeros(n,bool); hole[1:]=s[1:,4]<10; al=np.where(hole[l],1,al)
    e0,e1=max(0,EDGE_-8),EDGE_+9; band=cv2.morphologyEx((al[e0-12:e1+12]>.4).astype(np.uint8),cv2.MORPH_OPEN,np.ones((15,1),np.uint8))[12:-12]; band=cv2.dilate(band,np.ones((3,3),np.uint8)); al[e0:e1]*=band # nor is a line along it
    A=al[...,None]; c=np.where(A>.02,(a-B*(1-A))/np.maximum(A,.02),key.INK).clip(0,255); edge=cv2.dilate((al<.98).astype(np.uint8),np.ones((5,5),np.uint8))>0; low=~isg
    c[...,1]=np.where(edge&~low,np.minimum(c[...,1],np.maximum(c[...,0],c[...,2])+6),c[...,1]); q=np.minimum(c[...,0],c[...,2])-c[...,1]; pink=edge&low&(q>10); c[...,2]=np.where(pink,np.minimum(c[...,2],c[...,1]+8),c[...,2]); return np.round(np.dstack([c,al*255])).astype(np.uint8)
def shirt(a): r,g,b=[a[...,k].astype(int) for k in range(3)]; return (b-r>28)&(b>42)&(r<48)&(g<46)&(a[...,3]>200)
def suit(a): r,g,b=[a[...,k].astype(int) for k in range(3)]; return (r>120)&(r<218)&(g<r*.45)&(b<40)&(a[...,3]>200)
def coat(a): r,g,b=[a[...,k].astype(int) for k in range(3)]; return (abs(r-g)<16)&(b-r>-4)&(b-r<42)&(r>78)&(r<180)&(a[...,3]>200)
def hair(a): return (a[...,:3].max(-1)<46)&(a[...,3]>200)
def biggest(m,least,side=None,x=None):
    n,l,s,c=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=4); k=[i for i in range(1,n) if s[i,4]>=least and (x is None or x(c[i]))]
    return l==max(k,key=lambda i:s[i,4]) if k else None
def reach(m,seed):
    "how far it is from there to each spot of it, on the way through the figure"
    d=np.full(m.shape,1e6,np.float32); cur=(seed&m).astype(np.uint8); d[cur>0]=0; done=cur.copy(); M=m.astype(np.uint8); K=[np.ones((3,3),np.uint8),cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))]
    for i in range(1,900):
        new=cv2.bitwise_and(cv2.dilate(done,K[i&1]),M); f=(new>0)&(done==0)
        if not f.any(): break
        d[f]=i; done=new
    return d
def skin(a): r,g,b=[a[...,k].astype(int) for k in range(3)]; return (r>150)&(g>r*.48)&(g<r*.72)&(b>45)&(b<g+8)
EL=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
def split(a,extra):
    "a: a pair, rgba. -> what belongs to the second one (true), or None as long as there is nothing but a hand of him"
    m=a[...,3]>40; low=biggest(shirt(a),1200)
    if low is None: return None
    x0=np.nonzero(low)[1].mean(); cloth=cv2.morphologyEx((m&~skin(a)).astype(np.uint8),cv2.MORPH_OPEN,EL(3)); n,l,s,c=cv2.connectedComponentsWithStats(cloth,connectivity=4); K=[k for k in range(1,n) if s[k,4]>=120]; big={k:cv2.dilate((l==k).astype(np.uint8),EL(5))>0 for k in K}; mine={k for k in K if (low&(l==k)).sum()>.3*s[k,4] or (low&(l==k)).sum()>600}
    never=set()
    for k in K: # his trousers are brighter than those of the others
        q=a[l==k][:,:3].astype(int); q=q[(q[:,0]>150)&(q[:,1]<q[:,0]*.46)&(q[:,2]<40)]
        if len(q)>500: (mine if np.percentile(q[:,0],70)>223 else never).add(k)
    # shirt, trousers, boots: what lies side by side for a good while. Nobody touches the other with his clothes
    for _ in range(4):
        for k in K:
            if k not in mine and k not in never and any((big[k]&big[j]).sum()>210 for j in mine): mine.add(k)
    top=np.nonzero(low)[0].min(); rest=[]
    for k in K:
        if k in mine or c[k][0]<x0+30: continue
        if s[k,4]<4200 and c[k][1]<top+34 and abs(c[k][0]-x0)<185 and c[k][0]-x0<np.nonzero(low)[1].max()-x0+95: continue # his own head
        rest.append(k)
    if sum(s[k,4] for k in rest)<400: return None
    one=np.isin(l,list(mine)); two=np.isin(l,rest); A,B=reach(m&~two,one),reach(m&~one,two); r=B+extra<A; x=np.arange(m.shape[1])[None]; r|=(A>=1e6)&(B>=1e6)&(x>x0+60); r[two]=True; r[one]=False; return r&m
# ---- each of them by himself, as if he had a film of his own. The first picture of that is how he stands in the end: the films run backwards
FILMS={ # film of its own -> parts: which film, which half, first or second one, seen in a mirror, first picture
 'act_low_slant21':(('hole',0,0,True,0),('hole',1,0,True,0),('ledge',0,0,True,0)),
 'act_mag_behind21':(('hole',0,1,False,30),('ledge',0,1,False,0)),
 'act_brink_back21':(('hole',1,1,False,30),)}
SRC={'hole':('act_pair_hole21',((0,768),(768,1536)),(120,185)),'ledge':('act_pair_ledge22',((0,768),),(110,))}
CLIMB=((0,995.),(76,995.),(80,940.),(84,860.),(88,780.),(92,660.),(95,611.),(200,611.)) # the ground below her: she steps up
def drawings(which): return [f for f in range(0,123,2) if which!='ledge' or not 40<=f<=74]
def make():
    import pickle; R={}
    for which,(film,H,extra) in SRC.items():
        F=key.frames(D+'eleven/%s.mp4'%film); P=plate(F)
        for h,((x0,x1),e) in enumerate(zip(H,extra)):
            for f in drawings(which):
                a=cut(F[f],P)[:,x0:x1]; s=split(a,e) if which=='ledge' or f>=30 else None
                for who in (0,1):
                    if s is None and who: continue
                    q=a.copy(); q[(~s if who else s) if s is not None else np.zeros(a.shape[:2],bool)]=0; n,l,st,_=cv2.connectedComponentsWithStats((q[...,3]>40).astype(np.uint8),connectivity=8); main=cv2.dilate((l==1+int(np.argmax(st[1:,4]))).astype(np.uint8),EL(9))>0; small=np.array([bool(k) and (st[k,4]<(900 if not who else 350)) and not (main&(l==k)).any() for k in range(n)],bool); ok=~small; ok[0]=False; q[~(cv2.dilate(ok[l].astype(np.uint8),EL(2))>0)]=0; q[q[...,3]==0]=0; R.setdefault((which,h,who),[]).append((f,q))
            print(film,h,flush=True)
    for name,parts in FILMS.items():
        O=[]
        for which,h,who,mirror,first in parts:
            L=[(f,q) for f,q in R[which,h,who] if f>=first][::-1]; up=np.array([np.interp(f,*zip(*CLIMB))-611. if which=='ledge' and who else 0. for f,_ in L]); H_,W=L[0][1].shape[:2]; big=np.zeros((len(L),H_+80,W,4),np.uint8)
            for k,(f,q) in enumerate(L): u=int(round(up[k])); up[k]=u; v=q[u:]; big[k,80:80+len(v)]=v; big[k,max(0,80-u):80]=q[max(0,u-80):u]
            if mirror: big=big[:,:,::-1]
            al=big[...,3].max(0)>0; ys,xs=np.nonzero(al); y0,y1,u0,u1=max(0,ys.min()-4),min(H_+80,ys.max()+5),max(0,xs.min()-4),min(W,xs.max()+5); O.append(dict(P=big[:,y0:y1,u0:u1].copy(),frames=np.array([f for f,_ in L]),at=(u0,y0-80),mirror=mirror,W=W,up=up,x0=SRC[which][1][h][0])); print(name,which,h,who,O[-1]['P'].shape,flush=True)
        pickle.dump(O,open(D+'fig/%s.parts.pkl'%name,'wb'))
if __name__=='__main__':
    if sys.argv[1]=='make': make(); sys.exit()
    which=sys.argv[1]; F=key.frames(D+'eleven/%s.mp4'%{'hole':'act_pair_hole21','ledge':'act_pair_ledge22'}[which]); P=plate(F); T=[]
    for i in [int(v) for v in sys.argv[2].split(',')]:
        a=cut(F[i],P); o=key.on(a.astype(np.float32),(96,82,80))
        for (x0,x1),who,extra in ((((0,768),'mag',float(sys.argv[3])),((768,1536),'brink',float(sys.argv[4]))) if which=='hole' else (((0,768),'mag',float(sys.argv[3])),)):
            s=split(a[:,x0:x1],extra)
            if s is not None: v=o[:,x0:x1]; v[s]=v[s]*.55+np.float32((90,200,255))*.45
        o=o.clip(0,255).astype(np.uint8).copy(); cv2.putText(o,str(i),(6,34),0,1.1,(255,255,255),2); T.append(cv2.resize(o,None,fx=.42 if which=='hole' else .36,fy=.42 if which=='hole' else .36,interpolation=cv2.INTER_AREA))
    n=3 if which=='hole' else 7
    while len(T)%n: T.append(T[0]*0)
    cv2.imwrite('/tmp/x1.jpg',np.vstack([np.hstack(T[k:k+n]) for k in range(0,len(T),n)])[...,::-1],[1,90])
