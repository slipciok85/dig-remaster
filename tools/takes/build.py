"""everything one person does, seen from one side: python3 build.py low_side ... -> out/low_side.npz; low_turn ... -> the turns
names of the takes, each with D (n x h x w x 4), J (n x 33 x 2, painting pixels from the ground point), H (head)"""
import sys; sys.path.insert(0,'/home/claude/work/drawn')
import mid as _m; _old=_m.between; _m.between=lambda J,threads=1,less=1:_old(J,threads,less)
from walks import *
from runs import RUN,EARLY
from scipy.ndimage import gaussian_filter1d as gf
import time,loops
def joints(c):
    J=np.concatenate([gf(c.J[...,:2],1.1,axis=0,mode='nearest'),gf(c.head,1.1,axis=0,mode='nearest')[:,None]],1); return J # the last one: the head
def jat(J,T): T=np.clip(np.asarray(T,float),0,len(J)-1); i=np.minimum(T.astype(int),len(J)-2); f=(T-i)[:,None,None]; return J[i]*(1-f)+J[i+1]*f
def round_(J,k=7):
    "a cycle has no jump and no tremble: only its first overtones"
    F=np.fft.rfft(J,axis=0); F[k+1:]=0; return np.fft.irfft(F,n=len(J),axis=0)
def one(p,s):
    t_=time.time(); i=clip('idle_%s3'%s,p,s); w=clip(WALK[p,s],p,s); r=clip(RUN[s],p,s); C=[i,w,r]; k=None
    if s in ('front','slant','side'): k=clip('talk_%s3'%s,p,s); C.append(k)
    b=box(*C); O={}; S=put(i.D[0],i.x0,i.y0,b); Ji=joints(i); Js=Ji[0]
    # walking
    L,(t0,t1,t2)=loop(w,60,[e for e in beats(w) if e[0]>12][0][0]+5); L=[put(q,w.x0,w.y0,b) for q in L]; ph=np.arange(60)/60; T=time_of(ph,(t0,t1,t2)); Jw=joints(w); u=smooth((ph-.70)/.30)[:,None,None]; JL=round_(jat(Jw,T)*(1-u)+jat(Jw,T-(t2-t0))*u); O['walk']=(L,JL); held=[hold.count]
    # setting out as it was drawn, up to the first foot that comes down
    d=still(w,b,S); top=np.percentile(d,60); on=max(0.,float(w.t[np.argmax(d>.10*top)])-1.5); E=[e for e in beats(w) if e[0]>on+7.5]; j,foot=E[0][0],E[0][1]; f=0. if foot=='L' else .5; n=max(10,int(round((j-on)/24/1.5*60))); x=np.arange(n)/n; T=on+(j-on)*x; A=sample(w,T,1500,b); A[0]=S; v=smooth((x-.55)/.45); back=((f-(1-x)*(j-on)/(t2-t0))%1); A=morph(A,[L[int(round(q*60))%60] for q in back],v); A[0]=S
    JA=jat(Jw,T); JA=JA-JA[:1]+Js if np.abs(JA[0]-Js).mean()<14 else JA; vv=v[:,None,None]; JB=JL[(np.round(back*60).astype(int))%60]; JA=JA*(1-vv)+JB*vv; O['start']=(A,JA); O['joins']=f
    # and from the cycle to standing, for each foot
    for nme,h in (('stopL',0.),('stopR',.5)):
        m=25; x=np.arange(m)/m; q=np.round((h+x*.36)*60).astype(int)%60; v=smooth((x-.30)/.70); O[nme]=(morph([L[a] for a in q],[S]*m,v,3000),JL[q]*(1-v[:,None,None])+Js[None]*v[:,None,None])
    for nme,h in (('goL',0.),('goR',.5)):
        m=20; x=np.arange(m)/m; q=np.round((h-.30*(1-x))*60).astype(int)%60; v=smooth(x/.62); a=morph([S]*m,[L[z] for z in q],v,3000); a[0]=S; O[nme]=(a,Js[None]*(1-v[:,None,None])+JL[q]*v[:,None,None])
    # running
    R,(t0,t1,t2)=loop(r,40,EARLY[s],limit=3200); held.append(hold.count); R=[put(q,r.x0,r.y0,b) for q in R]; ph=np.arange(40)/40; T=time_of(ph,(t0,t1,t2)); Jr=joints(r); u=smooth((ph-.70)/.30)[:,None,None]; O['run']=(R,round_(jat(Jr,T)*(1-u)+jat(Jr,T-(t2-t0))*u,6))
    # what he does with himself, and how he talks
    for nme,c in (('idle',i),('talk',k)):
        if c is None: continue
        T=np.arange(0,c.end-1,2/3); D=sample(c,T,1500,b); held.append(hold.count); Jc=jat(joints(c),T); D[0]=S if nme=='idle' else D[0]; O[nme]=(D,Jc)
        # the way back to standing, exactly
        m=8; x=smooth((np.arange(m)+1)/m); D[-m:]=morph(D[-m:],[S]*m,x,3000); Jc[-m:]=Jc[-m:]*(1-x[:,None,None])+Js*x[:,None,None]
        if nme=='talk': D[:m]=morph([S]*m,D[:m],np.arange(m)/m,3000); D[0]=S; xx=(np.arange(m)/m)[:,None,None]; Jc[:m]=Js*(1-xx)+Jc[:m]*xx
    write(p,s,b,O); print('%s %s: %s  held %s  %d s'%(p,s,' '.join('%s %d'%(a,len(q[0])) for a,q in O.items() if isinstance(q,tuple)),held,time.time()-t_),flush=True)
def more(p,s):
    "the second way to talk"
    t_=time.time(); i=clip('idle_%s3'%s,p,s); c=clip('talk_%s4'%s,p,s); b=box(i,c); S=put(i.D[0],i.x0,i.y0,b); Js=joints(i)[0]; T=np.arange(0,c.end-1,2/3); D=sample(c,T,1500,b); held=hold.count; Jc=jat(joints(c),T); m=8; x=smooth((np.arange(m)+1)/m); D[-m:]=morph(D[-m:],[S]*m,x,3000); Jc[-m:]=Jc[-m:]*(1-x[:,None,None])+Js*x[:,None,None]; D[:m]=morph([S]*m,D[:m],np.arange(m)/m,3000); D[0]=S; xx=(np.arange(m)/m)[:,None,None]; Jc[:m]=Js*(1-xx)+Jc[:m]*xx; write(p,s+'_more',b,dict(talk2=(D,Jc))); print(p,s,'more: %d, held %d  %d s'%(len(D),held,time.time()-t_),flush=True)
def write(p,s,b,O):
    q={}
    for a,v in O.items():
        if isinstance(v,tuple): q[a+'_D']=np.stack(v[0]).astype(np.uint8); q[a+'_J']=np.asarray(v[1],np.float32)
        else: q[a]=np.float32(v)
    np.savez_compressed('/home/claude/work/drawn/out/%s_%s.npz'%(p,s),box=np.int32(b),**q)
def mirror(q,x0):
    "the other way round about the ground point -> picture, x0"
    return q[:,::-1].copy(),-(x0+q.shape[1])
def turned(c):
    "degrees for every frame, 0 to the viewer, 90 to the left"
    T=c.J; dx=T[:,11,0]-T[:,12,0]; dz=T[:,11,2]-T[:,12,2]; a=np.degrees(np.unwrap(np.arctan2(-dz,dx))); a=np.abs(a) if c.film=='turn_fb3' else 360-np.abs(a) if np.abs(a[-1])>200 else np.abs(a); a=gf(a,1.6,mode='nearest'); return a
def turns(p):
    t_=time.time(); O={}; F=clip('turn_fb3',p,'front'); B=clip('turn_bf3',p,'behind'); st={}
    for s in ('front','slant','side','back','behind'): c=clip('idle_%s3'%s,p,s); st[s]=(c.D[0],c.x0,c.y0,joints(c)[0])
    C=[(c.x0,c.y0,c.x0+c.D.shape[2],c.y0+c.D.shape[1]) for c in (F,B)]+[(x,y,x+d.shape[1],y+d.shape[0]) for d,x,y,_ in st.values()]; b=[min(q[0] for q in C),min(q[1] for q in C),max(q[2] for q in C),max(q[3] for q in C)]; m=max(-b[0],b[2]); b=(-m,b[1],m,b[3]) # as wide to either side: it is seen in the mirror too
    swap=np.arange(34); 
    for k in range(1,33): swap[k]=k
    for a_,b_ in ((1,4),(2,5),(3,6),(7,8),(9,10),(11,12),(13,14),(15,16),(17,18),(19,20),(21,22),(23,24),(25,26),(27,28),(29,30),(31,32)): swap[a_],swap[b_]=b_,a_
    def standing(s,mir):
        d,x,y,J=st[s]; J=J.copy()
        if mir: d,x=mirror(d,x); J=J[swap]; J[:,0]*=-1
        return put(d,x,y,b),J
    for nme,c,first,last in (('fb',F,'front','behind'),('bf',B,'behind','front')):
        a=turned(c); a=a-a[0] if nme=='fb' else a-a[-1]; go=a/a[-1] if nme=='fb' else 1-a/a[0]; mid_=int(np.argmax(go>.5)); i0=mid_-int(np.argmax(go[mid_::-1]<.04)); i1=mid_+int(np.argmax(go[mid_:]>.96)); lo,hi=max(0,i0-5.),min(c.end-1.,i1+8.); T=np.arange(lo,hi,2/3); D=sample(c,T,1800,b); held=hold.count; J=jat(joints(c),T); th=np.interp(T,np.arange(len(go)),np.clip(np.maximum.accumulate(go),0,1))*180; th=th if nme=='fb' else 180-th
        for q,s in ((0,first),(-1,last)):
            S,Js=standing(s,False); m=6; x=smooth((np.arange(m)+1)/m); idx=range(m) if q==0 else range(len(D)-m,len(D)); w=x[::-1] if q==0 else x; E=morph([D[z] for z in idx],[S]*m,w,3000)
            for z,e,ww in zip(idx,E,w): D[z]=e; J[z]=J[z]*(1-ww)+Js*ww
        O[nme]=(D,J); O[nme+'_deg']=th
        # from how he stands, half turned, into the turn and out of it again
        up=1 if nme=='fb' else -1
        for s,deg,mir in (('front',0,True),('slant',45,False),('side',90,False),('back',135,True),('behind',180,True)):
            for way in ('in','out'):
                if (way=='in' and deg==(180 if up>0 else 0)) or (way=='out' and deg==(0 if up>0 else 180)): continue
                S,Js=standing(s,mir); to=deg+up*(17 if way=='in' else -15); z=int(np.abs(th-to).argmin()); m=6; x=(np.arange(m)+1)/(m+1); zz=np.clip(z+(np.arange(m)-m+1 if way=='in' else np.arange(m)),0,len(D)-1); w=smooth(x) if way=='in' else 1-smooth(x); E=morph([S]*m,[D[q] for q in zz],w,3600); O['%s_%s_%d'%(nme,way,deg)]=(E,Js*(1-w[:,None,None])+J[zz]*w[:,None,None]); O['%s_%s_%d_at'%(nme,way,deg)]=float(zz[-1]+1 if way=='in' else zz[0])
        print('%s %s: frames %.0f-%.0f, %d drawings, held %d'%(p,nme,lo,hi,len(D),held),flush=True)
    write(p,'turn',b,O); print(p,'turns %d s'%(time.time()-t_),flush=True)
if __name__=='__main__':
    for a in sys.argv[1:]:
        p,s=a.split('_')[:2]; more(p,s) if a.endswith('_more') else turns(p) if s=='turn' else one(p,s); loops._clips.clear()
