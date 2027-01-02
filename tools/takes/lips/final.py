"""python3 final.py TAKES : where eyes and mouth are in every drawing, after the smeared heads have been changed for clear ones -> faces.pkl out of faces_exact.pkl and bake.pkl"""
import sys
FILE=sys.argv[1]; import takes; takes.Takes.__init__.__defaults__=(FILE,6)
from choose import *
E_=pickle.load(open('/home/claude/work/lips/eyes.pkl','rb'))
EX={f['id']:f for f in pickle.load(open('/home/claude/work/lips/faces_exact.pkl','rb'))}
def one(a):
    o,R=a; i=o['id']; p_='/dev/shm/m/R/%d.pkl'%i; R=pickle.load(open(p_,'rb')) if __import__('os').path.exists(p_) else {}; T=Takes(); t=T.T[i]; n=t['n']; p=t['person']; kind=t['kind']; F=Film(T,t); K=Look(F); Q_=Refs(T,p); loop=kind in (0,1,15,2,3); wrap='wrap' if loop else 'nearest'; o['more']=np.zeros((n,2),int); tones=[]; ok=np.zeros((n,3),bool); old={k:np.array(o[k]).copy() for k in ('m','sight','share','quiet','gone','lids')}
    for j,d in R.items():
        k=d['k']; Z=d['Z']; s_=old if d.get('film',i)==i else EX[d['film']]
        for b in range(3): o['m'][j,b]=(A3(s_['m'][k,b])@Z)[:2] if np.any(s_['m'][k][b]) else 0; o['sight'][j,b]=s_['sight'][k,b]
        o['share'][j]=np.where(np.asarray(s_['share'][k])>0,255,0) if d['clear'] else 0; o['quiet'][j]=255 if d['clear'] and s_['quiet'][k]>0 else 0; o['gone'][j]=s_['gone'][k]; o['lids'][j]=s_['lids'][k]
    for k in range(n):
        for b in range(3):
            if not o['share'][k,b]: continue
            v=int(o['sight'][k,b]); A=A3(o['m'][k,b]); s=max(ncc(K.part(k,A,Q_.box[v,b],0),z) for z in Q_.tpl[v,b]); ok[k,b]=s>=(.80,.84,.84)[b]-(.03 if k in R else 0)
            if b==2: q=np.array(E_[PEOPLE[p],SIGHT[v]]['skin'])[-3:]; d,x,y=F.q[k]; z=(np.linalg.inv(A)@np.c_[q,np.ones(len(q))].T)[:2].T-(x,y); tones+=[d[int(c),int(a),:3].astype(int) for a,c in z if 0<=a<d.shape[1]-1 and 0<=c<d.shape[0]-1 and d[int(c),int(a),3]>250]
    if len(tones)>20 and np.median([q[2]-q[0] for q in tones])>0: o['m'][:]=0; o['share'][:]=0; o['quiet'][:]=0; o['calm']=(0,0); return o,(0,0,0)
    two=(o['share'][:,1]>0)&(o['share'][:,2]>0); eyes=ok[:,2]&(ok[:,1]|~two); mouth=ok[:,0]; quiet=mouth&(o['quiet']>0); bad=int(((o['share'][:,2]>0)&~eyes).sum())
    def tidy(q,least):
        q=q.copy()
        for a,e in runs(q,loop):
            if e-a<least and not (not loop and (a==0 or e==n)): q[[k%n for k in range(a,e)]]=False
        for a,e in runs(~q,loop): # a drawing or two between good ones
            K_=[k%n for k in range(a,e)]
            if e-a<=2 and (loop or (a>0 and e<n)) and all(o['m'][k,2].any() for k in K_): q[K_]=True
        return q
    def ramp(on,steps):
        w=np.where(on,255,0)
        for a,e in runs(on,loop):
            if loop and e-a==n: continue
            G=[k%n for k in range(a,e)]
            for d in range(min(steps,len(G))):
                if loop or a>0: w[G[d]]=min(w[G[d]],(d+1)*255//(steps+1))
                if loop or e<n: w[G[-1-d]]=min(w[G[-1-d]],(d+1)*255//(steps+1))
        return w
    eyes=tidy(eyes,4); mouth=tidy(mouth,4); quiet=tidy(quiet&mouth,4); w=ramp(eyes,3)
    for b in (1,2): o['share'][:,b]=np.where([eyes[k] and o['m'][k,b].any() for k in range(n)],w,0)
    for k in range(n):
        if not eyes[k] and k not in R:
            for b in (1,2):
                if o['score'][k,b]<.6: o['m'][k,b]=0
    o['share'][:,0]=np.where(mouth,255,0); o['quiet']=ramp(quiet,3); return o,(len(R),bad,int(eyes.sum()))
if __name__=='__main__':
    L=pickle.load(open('faces_exact.pkl','rb')); T=Takes()
    with mp.Pool(2,maxtasksperchild=10) as Q: Z=list(Q.imap_unordered(one,[(o,None) for o in L]))
    L=sorted([o for o,_ in Z],key=lambda o:o['id']); pickle.dump(L,open('faces.pkl','wb')); import collections; D=collections.defaultdict(lambda:np.zeros(4)); print('not there after all',sum(w[1] for _,w in Z))
    for o in L: t=T.T[o['id']]; D[('suit ' if t['person']>2 else '')+KIND[t['kind']]+' '+SIGHT[t['sight']]]+=[o['n'],(o['share'][:,0]>0).sum(),(o['quiet']>0).sum(),(o['share'][:,2]>0).sum()]
    for k in sorted(D): print('%-20s drawings %5d mouth %3d%% while silent %3d%% eyes %3d%%'%(k,D[k][0],*(100*D[k][1:]/D[k][0])))
