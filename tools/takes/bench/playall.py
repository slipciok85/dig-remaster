"""python3 playall.py out.jpg costume[:anim] ...  : every animation of these costumes, above as it was painted, below as it is drawn now, one picture for a tenth of a second"""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2,subprocess,collections,os
from acts import load,art
A,P=load(); K={p['key']:i for i,p in enumerate(P)}
def traces(files=('/tmp/rm_trace1','/tmp/rm_trace2','/tmp/rm_trace3')):
    T=collections.OrderedDict()
    for f in files:
        if not os.path.exists(f): continue
        for l in open(f):
            q=l.split()
            if len(q)<4: continue
            c,a,d=map(int,q[:3]); S=[]
            for r in q[3:]:
                k,n=r.split('*'); i=K.get(int(k)); 
                if i is not None: S.append((i,int(n)))
            if not S: continue
            if len(S)>1 and S[0][1]>8: S[0]=(S[0][0],3)
            T.setdefault((c,tuple(S)),[]).append((a,d))
    return T
def mapped():
    import acttable; T,c=acttable.parts(); return {t['art']:t for t in T}
def old(p,W,H,ox,oy,k,mid=(0,0)):
    "the painting, k pixels for one of the game"
    c=np.zeros((H,W,3),np.float32)+np.float32((90,98,90))
    for (i,ax,ay,sc,fl,cut) in p['parts']:
        a=art(A,i)
        if a is None: continue
        if cut: a=a[:max(1,int(cut))]
        if fl: a=a[:,::-1]
        e=sc/p['fine']*k; M=np.float32([[e,0,ox+(ax-mid[0])*k],[0,e,oy+(ay-mid[1])*k]]); q=cv2.warpAffine(a.astype(np.float32),M,(W,H),flags=cv2.INTER_AREA if e<1 else cv2.INTER_LINEAR); c=c*(1-q[...,3:]/255)+q[...,:3]
    return c.clip(0,255).astype(np.uint8)
def middle(S):
    "of everything that is seen in it, in pixels of the game; what stands near its spot stays there"
    X=[];Y=[]
    for i,n in S:
        for (a,ax,ay,sc,fl,cut) in P[i]['parts']: w,h=A[a][:2]; e=sc/P[i]['fine']; X+=[ax,ax+w*e]; Y+=[ay,ay+(cut or h)*e]
    if not X: return 0,0
    x=(min(X)+max(X))/2; y=max(Y); return (0 if abs(x)<14 else x),(0 if abs(y)<8 else y)
def script(S,step=100):
    o=['A']; mx,my=middle(S)
    for i,n in S:
        p=P[i]; o.append('P %d %d'%(n*step,len(p['parts'])))
        for (a,ax,ay,sc,fl,cut) in p['parts']: w,h=A[a][:2]; o.append('%d %f %f %f %d %d %d %d'%(a,ax-mx,ay-my,sc,fl,cut,round(w*sc),round(h*sc)))
    o.append('.'); return '\n'.join(o)+'\n'
def run(S,step=100,W=200,H=170,ox=100,oy=150,k=1.75,every=6,data='/home/claude/work/testdata',out='/tmp/play.rgb'):
    r=subprocess.run(['/home/claude/work/drawn/engine/play',data,out,str(W),str(H),str(ox),str(oy),str(k/8),str(every)],input=''.join(script(s,step) for s in S),capture_output=True,text=True); (r.returncode and print('play ended with',r.returncode,r.stderr[-300:])); f=np.fromfile(out,np.uint8).reshape(-1,H,W,3); L=[]; at=0
    for l in r.stdout.split('\n'):
        if l.startswith('END'): c=int(l.split()[2]); L.append(f[at:at+c]); at+=c
    return L,r.stdout
if __name__=='__main__':
    T=traces(); want={}
    for q in sys.argv[2:]: c,_,a=q.partition(':'); want.setdefault(int(c),set()).update([int(a)] if a else [])
    L=[(c,S,ad) for (c,S),ad in T.items() if c in want and (not want[c] or any(a in want[c] for a,d in ad)) and (len(S)>1 or not want[c])]
    seen=set(); L=[q for q in L if not (len(q[1])==1 and any(q[1][0][0] in [i for i,_ in r[1]] for r in L if len(r[1])>1))]
    step=int(os.environ.get('STEP','100')); W,H=int(os.environ.get('W','150')),int(os.environ.get('H','150')); k=float(os.environ.get('K','1.75')); S=[list(q[1])[:60] for q in L]; S=[[(i,min(n,12)) for i,n in s] for s in S]; N,log=run(S,step,W=W,H=H,ox=W//2,oy=H-14,k=k); rows=[]; most=int(os.environ.get('MOST','24'))
    for (c,_,ad),s,n in zip(L,S,N):
        t=np.cumsum([0]+[m*step for _,m in s]); show=np.arange(len(n)) if len(n)<=most*2 else np.arange(most*2)
        for b in range(0,len(show),most):
            up=[];lo=[]
            for f in show[b:b+most]:
                i=min(len(s)-1,int(np.searchsorted(t,f*6*1000/60.+1e-6,'right'))-1); u=old(P[s[i][0]],W,H,W/2,H-14,k)[...,::-1].copy(); cv2.putText(u,'+'.join(str(q[0]) for q in P[s[i][0]]['parts'])[:18],(2,9),0,.3,(255,255,255),1); up.append(u); lo.append(n[f][...,::-1])
            up+=[np.zeros((H,W,3),np.uint8)]*(most-len(up)); lo+=[np.zeros((H,W,3),np.uint8)]*(most-len(lo)); a,b_=np.hstack(up),np.hstack(lo); a=np.ascontiguousarray(a); cv2.putText(a,'c%d a%s'%(c,','.join(str(x) for x in sorted({x for x,_ in ad}))[:30]),(2,H-4),0,.4,(120,255,255),1); rows+=[a,b_,np.zeros((4,a.shape[1],3),np.uint8)]
    if rows: cv2.imwrite(sys.argv[1],np.vstack(rows),[1,86]); print(sys.argv[1],np.vstack(rows).shape,len(L),'animations'); open('/tmp/play.log','w').write(log)
